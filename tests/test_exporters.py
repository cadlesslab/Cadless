"""Exporter tests (STEP, glTF). Marked build123d."""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.build123d


@pytest.fixture
def box():
    from build123d import Box

    return Box(12, 8, 4)


def test_step_export_and_roundtrip(box, tmp_path):
    from build123d import import_step

    from cadless.exporters import export_step

    path = export_step(box, str(tmp_path))
    assert path.endswith(".step")
    assert os.path.getsize(path) > 0

    reimported = import_step(path)
    assert reimported.volume == pytest.approx(box.volume, rel=1e-3)


def test_glb_export_is_valid_binary_gltf(box, tmp_path):
    from cadless.exporters import export_glb

    path = export_glb(box, str(tmp_path))
    assert path.endswith(".glb")
    assert os.path.getsize(path) > 0
    with open(path, "rb") as fh:
        magic = fh.read(4)
    assert magic == b"glTF"  # binary glTF container magic


def test_glb_deflection_is_configurable(tmp_path):
    """Meshed at the deflection asked for, as build123d's writer meshes it. The deflection
    is fine enough that one not passed through would change the mesh."""
    from build123d import Sphere, export_gltf

    from cadless.exporters import export_glb
    from tests.glb_bounds import read_glb

    ours = export_glb(Sphere(150), str(tmp_path), deflection=0.001)
    theirs = str(tmp_path / "theirs.glb")
    assert export_gltf(Sphere(150), theirs, binary=True, linear_deflection=0.001)

    assert _shape_of(read_glb(ours)[0]) == _shape_of(read_glb(theirs)[0])


def test_a_glb_leaves_no_mesh_behind_for_the_files_written_after_it(tmp_path):
    """An STL written after the GLB, from the same shape, is the STL written alone."""
    from build123d import Sphere

    from cadless.exporters import export_glb, export_stl

    alone = Path(export_stl(Sphere(150), str(tmp_path / "alone"))).read_bytes()
    after = Sphere(150)
    export_glb(after, str(tmp_path / "glb"))

    assert Path(export_stl(after, str(tmp_path / "after"))).read_bytes() == alone


def test_stl_export_is_valid_binary(box, tmp_path):
    import struct

    from cadless.exporters import export_stl

    path = export_stl(box, str(tmp_path))
    assert path.endswith(".stl")
    size = os.path.getsize(path)
    assert size > 84  # 80-byte header + 4-byte triangle count
    with open(path, "rb") as fh:
        count = struct.unpack("<I", fh.read(84)[80:84])[0]
    # binary STL is exactly header + count + 50 bytes per triangle
    assert size == 84 + 50 * count
    assert count == 12  # a box tessellates to 12 triangles


def test_obj_export_structure_matches_tessellation(box, tmp_path):
    from cadless.exporters import export_obj

    verts, tris = box.tessellate(0.1)
    path = export_obj(box, str(tmp_path))
    assert path.endswith(".obj")

    lines = open(path).read().splitlines()
    v_lines = [ln for ln in lines if ln.startswith("v ")]
    f_lines = [ln for ln in lines if ln.startswith("f ")]
    assert len(v_lines) == len(verts)
    assert len(f_lines) == len(tris) == 12
    # OBJ indices are 1-based and within range
    for ln in f_lines:
        idx = [int(tok) for tok in ln.split()[1:]]
        assert len(idx) == 3
        assert all(1 <= i <= len(verts) for i in idx)


def test_exporters_registry_covers_all_formats():
    from cadless.exporters import EXPORTERS

    assert set(EXPORTERS) == {"step", "glb", "stl", "obj"}


# --- where a located shape is drawn ---------------------------------------
#
# A shape carries a Location of its own: algebra placement gives it one, moving
# a part gives it one, and so does every solid split out of a multi-solid
# result. The GLB has to draw each of them where the shape is, or the parts of
# one build are drawn out of place relative to each other.


def _located_solid():
    from build123d import Box, Pos

    return Pos(0, 70, 50) * Box(10, 20, 30)


def _located_part():
    # Turned as well as moved: a location's rotation has to reach the drawing
    # too, not only its translation.
    from build123d import Box, BuildPart, Pos, Rot

    with BuildPart() as built:
        Box(10, 20, 30)
    return Pos(0, 70, 50) * Rot(0, 0, 30) * built.part


def _located_shell():
    from build123d import Box, Pos, Shell

    return Pos(0, 70, 50) * Shell(Box(10, 20, 30).faces())


def _moved_compound_holding_a_moved_child():
    # Two locations in a chain: the child's inside the compound, the compound's
    # own outside it. Both have to be composed, in that order.
    from build123d import Box, Compound, Pos

    return Compound(children=[Pos(100, 0, 0) * Box(10, 20, 30)]).moved(Pos(0, 70, 50))


@pytest.mark.parametrize(
    "build",
    [_located_solid, _located_part, _located_shell, _moved_compound_holding_a_moved_child],
    ids=["solid", "part", "shell", "moved-compound"],
)
def test_a_located_shape_is_drawn_where_it_is(build, tmp_path):
    """The GLB draws the shape inside its own bounding box, read in the CAD frame.

    Read through every node transform down to the mesh, as a viewer reads it, so
    a shape whose placement is written onto the wrong side of the file's Z-up to
    Y-up turn is caught however the file nests it.
    """
    from cadless.exporters import export_glb
    from tests.glb_bounds import PLACEMENT_TOLERANCE_MM, glb_world_bounds

    # Tessellation puts a box's vertices on its corners, so the drawn bounds
    # of every shape here are its bounding box, not an approximation of it.
    shape = build()
    expected = shape.bounding_box()
    low, high = glb_world_bounds(export_glb(shape, str(tmp_path)))
    assert [*low, *high] == pytest.approx(
        [*expected.min, *expected.max], abs=PLACEMENT_TOLERANCE_MM
    )


def _drawn_names_and_colours(path):
    """Each drawn node's name with the base colours of the materials it is drawn in."""
    from tests.glb_bounds import read_glb

    document, _ = read_glb(path)
    materials = document.get("materials", [])
    drawn = set()
    for node in document["nodes"]:
        if "mesh" not in node:
            continue
        for primitive in document["meshes"][node["mesh"]]["primitives"]:
            # A primitive with no material is drawn in the viewer's default,
            # which is a colour lost, so it is recorded rather than skipped.
            index = primitive.get("material")
            colour = (
                None
                if index is None
                else tuple(materials[index]["pbrMetallicRoughness"]["baseColorFactor"])
            )
            drawn.add((node.get("name"), colour))
    return drawn


def test_a_located_part_keeps_its_name_and_colour(tmp_path):
    """Placing it right must not cost the part what it is called or how it looks.

    The writer files a shape's label as its node name and its colour as its
    material, so both are compared with what the writer gives the same shape
    when handed it directly -- where they are right, and only the place is not.
    """
    from build123d import Color, export_gltf

    from cadless.exporters import export_glb

    shape = _located_solid()
    shape.label = "bracket"
    shape.color = Color(0.8, 0.1, 0.1)
    ours = export_glb(shape, str(tmp_path), name="ours")
    direct = str(tmp_path / "direct.glb")
    export_gltf(shape, direct, binary=True)
    drawn = _drawn_names_and_colours(ours)
    assert drawn == _drawn_names_and_colours(direct)
    # Not a comparison of two empty sets: the label is there to be lost.
    assert {name for name, _ in drawn} == {"bracket"}


def test_a_part_exported_out_of_an_assembly_stays_in_it(tmp_path):
    """Exporting one part of an assembly does not take it out of the assembly.

    A shape adopted as another compound's child leaves the compound it was in,
    and that compound loses its geometry with it -- so the export must never be
    the thing that adopts the caller's own object.
    """
    from build123d import Box, Compound, Pos

    from cadless.exporters import export_glb

    first = Pos(100, 0, 0) * Box(10, 20, 30)
    second = Pos(0, 70, 50) * Box(10, 20, 30)
    assembly = Compound(children=[first, second])
    export_glb(second, str(tmp_path))
    assert second.parent is assembly


def test_exporting_a_located_shape_leaves_it_editable(tmp_path):
    """The caller's shape can still be built on after it has been exported.

    OCCT freezes a shape once it is put into a compound, and from then on its
    builder refuses to add anything to it or take anything out. A copy that
    shares the caller's underlying shape would freeze the caller's along with it.
    """
    from cadless.exporters import export_glb

    shape = _located_solid()
    export_glb(shape, str(tmp_path))
    assert shape.wrapped.Free()


def test_a_shape_with_no_location_of_its_own_is_written_as_before(tmp_path):
    """A shape already at the identity is handed to the writer untouched.

    Byte for byte the file a direct export writes. Most builds are such a shape,
    and adding a level of nesting to every one of them would change every file
    anything downstream already reads, to fix a placement that was right.
    """
    from pathlib import Path

    from build123d import Box, Color, export_gltf

    from cadless.exporters import export_glb

    shape = Box(10, 20, 30)
    shape.label = "bracket"
    shape.color = Color(0.8, 0.1, 0.1)
    ours = export_glb(shape, str(tmp_path), name="ours", deflection=0.1)
    direct = tmp_path / "direct.glb"
    export_gltf(shape, str(direct), binary=True, linear_deflection=0.1)
    assert Path(ours).read_bytes() == direct.read_bytes()


# --- the whole assembly as one file ----------------------------------------


def _car():
    from build123d import Box, Color, Compound, Cylinder, Pos

    def named(shape, label, color=None):
        shape.label = label
        if color is not None:
            shape.color = color
        return shape

    chassis = named(Box(30, 40, 4), "chassis")
    axle = named(Box(20, 1, 1), "axle_f")
    wheel_fl = named(Pos(-10, 0, 0) * Cylinder(3, 2), "wheel_fl", Color(1, 0, 0))
    wheel_fr = named(Pos(10, 0, 0) * Cylinder(3, 2), "wheel_fr", Color(1, 0, 0))
    front = Compound(children=[axle, wheel_fl, wheel_fr], label="front_axle")
    front.location = Pos(0, 25, 0)
    car = Compound(children=[chassis, front], label="car")
    car.location = Pos(100, 0, 0)
    return car


def _named_nodes(document: dict) -> list[dict]:
    """Every named node, in the order a depth-first walk from the scene meets them."""
    nodes = document["nodes"]
    found: list[dict] = []

    def walk(index: int) -> None:
        if nodes[index].get("name"):
            found.append(nodes[index])
        for child in nodes[index].get("children", []):
            walk(child)

    for root in document["scenes"][document.get("scene", 0)]["nodes"]:
        walk(root)
    return found


def test_the_assembly_glb_names_every_part_and_group_in_tree_order(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.glb_bounds import read_glb

    paths = export_assembly(build_tree(_car()), str(tmp_path))

    document, _ = read_glb(paths["assembly_glb"])
    assert [node["name"] for node in _named_nodes(document)] == [
        "car",
        "chassis",
        "front_axle",
        "axle_f",
        "wheel_fl",
        "wheel_fr",
    ]


def test_the_assembly_glb_gives_each_coloured_part_its_colour(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.glb_bounds import read_glb

    paths = export_assembly(build_tree(_car()), str(tmp_path))

    document, _ = read_glb(paths["assembly_glb"])
    colours = {}
    for node in _named_nodes(document):
        if "mesh" not in node:
            continue
        index = document["meshes"][node["mesh"]]["primitives"][0].get("material")
        material = document["materials"][index] if index is not None else {}
        colours[node["name"]] = material.get("pbrMetallicRoughness", {}).get("baseColorFactor")
    assert colours["wheel_fl"] == pytest.approx([1.0, 0.0, 0.0, 1.0])
    assert colours["wheel_fr"] == pytest.approx([1.0, 0.0, 0.0, 1.0])
    assert colours["chassis"] is None


def test_the_assembly_step_names_its_products_by_the_labels(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    paths = export_assembly(build_tree(_car()), str(tmp_path))

    text = Path(paths["assembly_step"]).read_text()
    for label in ("car", "chassis", "front_axle", "axle_f", "wheel_fl", "wheel_fr"):
        assert f"PRODUCT('{label}'" in text, label


def test_the_assembly_files_hold_the_parts_where_they_sit_at_the_export_scale(tmp_path):
    """Written from the tree's parts, so the whole file is scaled the way each part is."""
    from build123d import import_step

    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.glb_bounds import PLACEMENT_TOLERANCE_MM, glb_world_bounds

    car = _car()
    bb = car.bounding_box()
    expected = [2 * v for v in (*bb.min, *bb.max)]

    paths = export_assembly(build_tree(car, scale=2.0), str(tmp_path))

    low, high = glb_world_bounds(paths["assembly_glb"])
    assert [*low, *high] == pytest.approx(expected, abs=0.05)
    step_bb = import_step(paths["assembly_step"]).bounding_box()
    assert [*step_bb.min, *step_bb.max] == pytest.approx(expected, abs=PLACEMENT_TOLERANCE_MM)


def test_sibling_groups_that_share_a_label_are_two_nodes_in_part_order(tmp_path):
    from build123d import Box, Compound, Pos

    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.glb_bounds import read_glb

    def named(shape, label):
        shape.label = label
        return shape

    def axle(y, left, right):
        return Compound(
            children=[
                named(Pos(0, y, 0) * Box(1, 1, 1), left),
                named(Pos(3, y, 0) * Box(1, 1, 1), right),
            ],
            label="axle",
        )

    car = Compound(
        children=[
            axle(0, "fl", "fr"),
            axle(10, "rl", "rr"),
            named(Pos(0, 5, 0) * Box(9, 1, 1), "chassis"),
        ]
    )

    paths = export_assembly(build_tree(car), str(tmp_path))

    document, _ = read_glb(paths["assembly_glb"])
    assert [node["name"] for node in _named_nodes(document)] == [
        "axle",
        "fl",
        "fr",
        "axle",
        "rl",
        "rr",
        "chassis",
    ]


def test_a_whole_glb_the_writer_could_not_write_fails_the_export_naming_it(tmp_path):
    """The writer says so by its return value; a path to a missing file is not returned."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    (tmp_path / "assembly.glb").mkdir()

    with pytest.raises(RuntimeError, match="assembly.glb"):
        export_assembly(build_tree(_car()), str(tmp_path))


def test_a_part_glb_the_writer_could_not_write_fails_the_export_naming_it(tmp_path):
    from build123d import Box

    from cadless.exporters import export_glb

    (tmp_path / "model.glb").mkdir()

    with pytest.raises(RuntimeError, match="model.glb"):
        export_glb(Box(1, 1, 1), str(tmp_path))


def _named_outside_ascii():
    from build123d import Box, Color, Compound, Pos

    front = Box(10, 10, 10)
    front.label = "\uc55e \ubc14\ud034"
    seat = Pos(20, 0, 0) * Box(10, 10, 10)
    seat.label = "caf\u00e9"
    seat.color = Color(1, 0, 0, 1)
    lid = Pos(40, 0, 0) * Box(10, 10, 10)
    lid.label = "lid"
    body = Compound(children=[front, seat], label="\ucc28\uccb4")
    return Compound(children=[body, lid], label="toy")


def test_the_assembly_glb_names_parts_and_groups_outside_ascii_as_they_are(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.glb_bounds import read_glb

    paths = export_assembly(build_tree(_named_outside_ascii()), str(tmp_path))

    document, _ = read_glb(paths["assembly_glb"])
    assert [node["name"] for node in _named_nodes(document)] == [
        "toy",
        "\ucc28\uccb4",
        "\uc55e \ubc14\ud034",
        "caf\u00e9",
        "lid",
    ]


def test_the_assembly_step_names_products_outside_ascii_as_they_are(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    paths = export_assembly(build_tree(_named_outside_ascii()), str(tmp_path))

    text = Path(paths["assembly_step"]).read_bytes().decode("utf-8")
    for label in ("toy", "\ucc28\uccb4", "\uc55e \ubc14\ud034", "caf\u00e9", "lid"):
        assert f"PRODUCT('{label}'" in text, label


def _shape_of(document: dict) -> list:
    """What a reader of the file finds, without the bytes: each node's name, transform,
    whether it draws a mesh, how many points each of its primitives holds, and its children,
    from the scene down; and each mesh's material colour."""
    nodes = document["nodes"]

    def node(index: int) -> dict:
        n = nodes[index]
        mesh = document["meshes"][n["mesh"]] if "mesh" in n else None
        colours = None
        if mesh is not None:
            colours = [
                document["materials"][p["material"]]["pbrMetallicRoughness"].get("baseColorFactor")
                if "material" in p
                else None
                for p in mesh["primitives"]
            ]
        return {
            "name": n.get("name"),
            "rotation": [round(v, 6) for v in n.get("rotation", [])],
            "translation": [round(v, 6) for v in n.get("translation", [])],
            "points": None
            if mesh is None
            else [
                (
                    document["accessors"][p["attributes"]["POSITION"]]["count"],
                    document["accessors"][p["indices"]]["count"],
                )
                for p in mesh["primitives"]
            ],
            "colours": colours,
            "children": [node(c) for c in n.get("children", [])],
        }

    return [node(i) for i in document["scenes"][document.get("scene", 0)]["nodes"]]


def test_the_assembly_glb_has_the_shape_build123d_gave_it(tmp_path):
    """Written by the engine, and read the same way: the same nodes, names, placements,
    meshes and colours build123d's own writer gives an ASCII-named build."""
    from build123d import export_gltf

    from cadless.assembly_tree import build_tree
    from cadless.config import settings
    from cadless.exporters import _assembly_compound, export_assembly
    from tests.glb_bounds import read_glb

    tree = build_tree(_car())
    ours = export_assembly(tree, str(tmp_path / "ours"))["assembly_glb"]
    theirs = str(tmp_path / "theirs.glb")
    assert export_gltf(
        _assembly_compound(tree), theirs, binary=True, linear_deflection=settings.gltf_deflection
    )

    assert _shape_of(read_glb(ours)[0]) == _shape_of(read_glb(theirs)[0])


def test_a_part_file_names_a_label_outside_ascii_as_it_is(tmp_path):
    """A one-part build is exported as its own result, label and all."""
    from build123d import Box

    from cadless.exporters import export_glb, export_step
    from tests.glb_bounds import read_glb

    part = Box(10, 10, 10)
    part.label = "\ubc14\ud034"

    document, _ = read_glb(export_glb(part, str(tmp_path)))
    assert [node["name"] for node in _named_nodes(document)] == ["\ubc14\ud034"]
    text = Path(export_step(part, str(tmp_path))).read_bytes().decode("utf-8")
    assert "PRODUCT('\ubc14\ud034'" in text


def test_a_placed_part_file_has_the_shape_build123d_gave_it(tmp_path):
    from build123d import Box, Pos, export_gltf

    from cadless.config import settings
    from cadless.exporters import _location_as_a_child, export_glb
    from tests.glb_bounds import read_glb

    part = Pos(5, -3, 2) * Box(10, 6, 4)
    part.label = "block"
    ours = export_glb(part, str(tmp_path / "ours"))
    theirs = str(tmp_path / "theirs.glb")
    assert export_gltf(
        _location_as_a_child(part), theirs, binary=True, linear_deflection=settings.gltf_deflection
    )

    assert _shape_of(read_glb(ours)[0]) == _shape_of(read_glb(theirs)[0])


def test_a_step_file_the_writer_could_not_write_fails_the_export_naming_it(tmp_path):
    from build123d import Box

    from cadless.exporters import export_step

    (tmp_path / "model.step").mkdir()

    with pytest.raises(RuntimeError, match="model.step"):
        export_step(Box(1, 1, 1), str(tmp_path))


def _step_data(path: str) -> list[str]:
    """A STEP file's data section as the entities it holds: each line with the numbers
    that tie entities together blanked, in sorted order. The writers number and order
    the entities as they meet them, and the colours of two parts come out in either
    order; what a reader finds does not depend on it."""
    import re

    text = Path(path).read_bytes().decode("utf-8")
    data = text[text.index("DATA;") :]
    data = re.sub(
        r"NEXT_ASSEMBLY_USAGE_OCCURRENCE\('[^']*'", "NEXT_ASSEMBLY_USAGE_OCCURRENCE('#'", data
    )
    return sorted(re.sub(r"#\d+", "#", data).splitlines())


def test_the_assembly_step_has_the_data_build123d_gave_it(tmp_path):
    """The same products, names, colours, units, tolerances and curves build123d's own
    writer gives an ASCII-named build."""
    from build123d import export_step as build123d_export_step

    from cadless.assembly_tree import build_tree
    from cadless.exporters import _assembly_compound, export_assembly

    tree = build_tree(_car())
    ours = export_assembly(tree, str(tmp_path / "ours"))["assembly_step"]
    theirs = str(tmp_path / "theirs.step")
    build123d_export_step(_assembly_compound(tree), theirs)

    assert _step_data(ours) == _step_data(theirs)


def test_a_step_names_an_unlabelled_part_and_takes_its_uncertainty_as_build123d_did(tmp_path):
    """A part with no label is named by the shape tool, and the file's uncertainty is the
    parts' average tolerance: neither shows on a build whose parts are all labelled and
    share a tolerance."""
    from build123d import Box, Compound, Pos
    from build123d import export_step as build123d_export_step
    from OCP.ShapeFix import ShapeFix_ShapeTolerance

    from cadless.exporters import export_step

    def kit():
        loose = Pos(20, 0, 0) * Box(10, 10, 10)
        loose.label = "loose"
        ShapeFix_ShapeTolerance().SetTolerance(loose.wrapped, 0.01)
        return Compound(children=[Box(10, 10, 10), loose], label="kit")

    ours = export_step(kit(), str(tmp_path / "ours"))
    theirs = str(tmp_path / "theirs.step")
    build123d_export_step(kit(), theirs)

    assert _step_data(ours) == _step_data(theirs)


def test_the_assembly_step_reads_back_with_each_part_s_colour(tmp_path):
    from build123d import import_step

    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    paths = export_assembly(build_tree(_car()), str(tmp_path))

    read: dict[str, tuple | None] = {}

    def walk(shape) -> None:
        read[shape.label] = None if shape.color is None else tuple(shape.color)
        for child in getattr(shape, "children", ()) or ():
            walk(child)

    walk(import_step(paths["assembly_step"]))
    assert read == {
        "car": None,
        "chassis": None,
        "front_axle": None,
        "axle_f": None,
        "wheel_fl": (1.0, 0.0, 0.0, 1.0),
        "wheel_fr": (1.0, 0.0, 0.0, 1.0),
    }


@pytest.mark.parametrize("written", ["a part's STEP", "the whole assembly"])
def test_the_writers_keep_occt_quiet_on_the_console(written, tmp_path, capfd):
    """A worker's result is read from its standard output.

    OCCT's messenger is one per process, and any writer that ran before this test has
    quietened it, so it is set talking first and put back as it was after. A part's
    STEP is written alone as well: it must not lean on a GLB written before it."""
    from OCP.Message import Message, Message_Gravity

    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly, export_step

    printers = list(Message.DefaultMessenger_s().Printers())
    levels = [printer.GetTraceLevel() for printer in printers]
    for printer in printers:
        printer.SetTraceLevel(Message_Gravity.Message_Info)
    try:
        if written == "a part's STEP":
            export_step(_car(), str(tmp_path))
        else:
            export_assembly(build_tree(_car()), str(tmp_path))
    finally:
        for printer, level in zip(printers, levels, strict=True):
            printer.SetTraceLevel(level)

    out, _ = capfd.readouterr()
    assert "Statistics" not in out and str(tmp_path) not in out


def test_the_writers_leave_no_document_behind(tmp_path):
    """A worker writes file after file; a document kept for each would never be let go."""
    from OCP.XCAFApp import XCAFApp_Application

    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    application = XCAFApp_Application.GetApplication_s()
    before = application.NbDocuments()

    export_assembly(build_tree(_car()), str(tmp_path))

    assert application.NbDocuments() == before


# --- the kinds a caller asks a run for --------------------------------------


def test_asking_for_nothing_is_read_as_no_request():
    from cadless.exporters import read_kinds

    assert read_kinds(None) is None


@pytest.mark.parametrize(
    ("asked", "read"),
    [
        (["glb", "step"], ("step", "glb")),
        (("obj",), ("obj",)),
        (["obj", "step", "obj", "step"], ("step", "obj")),
    ],
    ids=["out of order", "a tuple", "each twice"],
)
def test_a_request_is_read_as_the_registry_s_kinds_in_the_registry_s_order(asked, read):
    from cadless.exporters import read_kinds

    assert read_kinds(asked) == read


@pytest.mark.parametrize(
    ("asked", "fault"),
    [
        ([], "the list names no kind"),
        ("stl", "the kinds are the text 'stl' rather than a list of names"),
        ({"glb": True}, "the kinds are of type dict rather than a list of names"),
        (["glb", ["stl"]], "entry 1 is not text"),
        ([{}, "glb"], "entry 0 is not text"),
        (["glb", None], "entry 1 is not text"),
        (["glb", b"stl"], "entry 1 is not text"),
        (["glb", "dxf"], "dxf is not an export kind (step, glb, stl, obj)"),
        (["STL"], "STL is not an export kind (step, glb, stl, obj)"),
        (["assembly_glb"], "assembly_glb is a whole-assembly file, written with its kind glb"),
        (["assembly.step"], "assembly.step is a whole-assembly file, written with its kind step"),
    ],
    ids=[
        "an empty list",
        "a bare name",
        "no list",
        "an entry that is a list",
        "a first entry that is no text",
        "an entry that is nothing",
        "an entry in bytes",
        "an unknown name",
        "a name in capitals",
        "a whole file by its kind",
        "a whole file by its name",
    ],
)
def test_a_request_that_cannot_be_used_is_refused_with_its_fault_named(asked, fault):
    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds(asked)

    assert str(refused.value) == fault


def test_a_long_name_is_cut_short_where_a_refusal_repeats_it():
    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds(["x" * 5000])

    assert str(refused.value) == "x" * 40 + "... is not an export kind (step, glb, stl, obj)"


def test_a_long_text_given_for_the_list_is_cut_short_where_a_refusal_repeats_it():
    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds("x" * 5000)

    assert str(refused.value) == (
        "the kinds are the text '" + "x" * 40 + "...' rather than a list of names"
    )


def test_a_name_that_breaks_the_line_is_repeated_on_one_line():
    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds(["st\nl\x1b[31m"])

    assert str(refused.value) == "st\\nl\\x1b[31m is not an export kind (step, glb, stl, obj)"


def test_what_a_refusal_repeats_of_a_long_name_does_not_turn_on_what_lies_past_the_start_it_reads():
    from cadless.exporters import read_kinds

    # Read to its end, the second kind of quote would have the first one escaped.
    with pytest.raises(ValueError) as refused:
        read_kinds(["it's" + "x" * 50 + '"'])

    assert str(refused.value) == (
        "it's" + "x" * 36 + "... is not an export kind (step, glb, stl, obj)"
    )


def test_the_registry_as_it_stands_is_the_one_a_request_is_read_against(monkeypatch):
    from cadless import exporters

    monkeypatch.setattr(exporters, "EXPORTERS", {"mesh": None, "brep": None})

    assert exporters.read_kinds(["brep", "mesh"]) == ("mesh", "brep")
    with pytest.raises(ValueError) as refused:
        exporters.read_kinds(["step"])
    assert str(refused.value) == "step is not an export kind (mesh, brep)"


def _answered(self, *args, **kwargs):
    raise AssertionError("the caller's own text answered for itself")


#: What an object and its class are made with.
_MADE_WITH = {"__new__", "__init__", "__class__", "__init_subclass__", "__subclasshook__"}

#: A caller's own kind of text: every other method ``str`` has fails the test.
_OwnText = type(
    "_OwnText",
    (str,),
    {
        name: _answered
        for name in dir(str)
        if callable(getattr(str, name)) and name not in _MADE_WITH
    },
)


def test_a_name_handed_over_as_a_caller_s_own_kind_of_text_is_not_what_is_looked_up():
    from cadless.exporters import read_kinds

    assert read_kinds([_OwnText("glb")]) == ("glb",)


def test_an_entry_that_only_says_it_is_text_is_not_taken_for_text():
    from unittest.mock import Mock

    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds(["glb", Mock(spec=str)])

    assert str(refused.value) == "entry 1 is not text"


def test_what_only_says_it_is_text_is_named_by_the_type_it_has():
    from unittest.mock import Mock

    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds(Mock(spec=str))

    assert str(refused.value) == "the kinds are of type Mock rather than a list of names"


def test_a_type_is_asked_nothing_its_own_class_could_answer_for_it():
    from cadless.exporters import read_kinds

    class Answering(type):
        __hash__ = type.__hash__

        def __eq__(cls, other):
            raise AssertionError("compared")

        @property
        def __name__(cls):
            raise AssertionError("asked its name")

    class Handed(metaclass=Answering):
        pass

    with pytest.raises(ValueError) as refused:
        read_kinds(Handed())

    assert str(refused.value) == "the kinds are of type Handed rather than a list of names"


def test_a_type_named_in_a_caller_s_own_kind_of_text_is_named_in_plain_text():
    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds(type(_OwnText("Handed"), (), {})())

    assert str(refused.value) == "the kinds are of type Handed rather than a list of names"


def test_a_caller_s_own_kind_of_text_given_for_the_list_is_repeated_in_plain_text():
    from cadless.exporters import read_kinds

    with pytest.raises(ValueError) as refused:
        read_kinds(_OwnText("stl"))

    assert str(refused.value) == "the kinds are the text 'stl' rather than a list of names"


def test_a_caller_s_own_kind_of_list_is_refused_without_being_walked():
    from cadless.exporters import read_kinds

    class Walked(list):
        def __iter__(self):
            raise AssertionError("walked")

    with pytest.raises(ValueError) as refused:
        read_kinds(Walked(["glb"]))

    assert str(refused.value) == "the kinds are of type Walked rather than a list of names"


def test_the_whole_glb_alone_is_written_where_glb_alone_is_asked(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    paths = export_assembly(build_tree(_car()), str(tmp_path), kinds=("glb",))

    assert paths == {"assembly_glb": str(tmp_path / "assembly.glb")}
    assert [written.name for written in tmp_path.iterdir()] == ["assembly.glb"]


def test_the_whole_step_alone_is_written_where_step_alone_is_asked(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    paths = export_assembly(build_tree(_car()), str(tmp_path), kinds=("step",))

    assert paths == {"assembly_step": str(tmp_path / "assembly.step")}
    assert [written.name for written in tmp_path.iterdir()] == ["assembly.step"]


def test_the_whole_is_not_put_together_where_neither_of_its_kinds_is_asked(tmp_path, monkeypatch):
    from cadless import exporters
    from cadless.assembly_tree import build_tree

    def put_together(tree):
        raise AssertionError("the whole was put together for no file")

    tree = build_tree(_car())
    monkeypatch.setattr(exporters, "_assembly_compound", put_together)

    assert exporters.export_assembly(tree, str(tmp_path), kinds=("stl",)) == {}
    assert list(tmp_path.iterdir()) == []


# --- a solid a build places several times -----------------------------------

#: Names outside ASCII, spelled by code point so that no editor can respell them:
#: a Hangul syllable, a word whose letters are joined by signs, and an accent
#: written as a mark of its own after its letter.
_NAIL = chr(0xBABB)
_SCREW = "".join(map(chr, (0x938, 0x94D, 0x915, 0x94D, 0x930, 0x942)))
_CAFE = "cafe" + chr(0x301)


@pytest.mark.parametrize(
    ("names", "named"),
    [
        (["peg 1", "peg 2", "peg 12"], "peg"),
        (["bolt", "bolt"], "bolt"),
        (["7", "7"], "7"),
        (["part1", "part12"], "part"),
        (["M3 1", "M3 12"], "M3"),
        (["M3x10 a", "M3x10 b"], "M3x10"),
        (["wheel_fl", "wheel_fr"], "wheel"),
        (["bolt_left", "bolt_long"], "bolt"),
        (["peg", "peg 2"], "peg"),
        (["left bracket", "right bracket"], "bracket"),
        (["bracket", "left bracket"], "bracket"),
        (["front left wheel", "front right wheel"], "front"),
        (["2 left wheel", "2 right wheel"], "wheel"),
        (["bracket", "brace"], ""),
        (["alpha", "zeta"], ""),
        (["1", "2"], ""),
        (["a 1", "b 1"], ""),
        ([f"{_NAIL} 1", f"{_NAIL} 2"], _NAIL),
        ([f"{_SCREW} 1", f"{_SCREW} 2"], _SCREW),
        ([f"{_CAFE} 1", f"{_CAFE} 2"], _CAFE),
    ],
    ids=[
        "a number after a space",
        "one name",
        "one name that is a number",
        "a number run on",
        "a number among the shared words",
        "a letter after",
        "letters after an underscore",
        "words that begin alike after the shared one",
        "one name the start of another",
        "the last word shared",
        "one name the end of another",
        "words shared at both ends",
        "a number shared at the start and a word at the end",
        "one word begun alike",
        "nothing shared",
        "numbers alone",
        "only a number shared",
        "a syllable",
        "letters joined by signs",
        "an accent written as its own mark",
    ],
)
def test_a_solid_placed_several_times_is_named_by_the_whole_words_its_placements_share(
    names, named
):
    """Never by one placement's own name, unless every placement has it."""
    from cadless.exporters import _definition_name

    assert _definition_name(names) == named


_RED = (1.0, 0.0, 0.0, 1.0)
_BLUE = (0.0, 0.0, 1.0, 1.0)


def _three_pegs(names=("peg 1", "peg 2", "peg 3"), colours=(_RED, _BLUE, None), row=None):
    """One solid placed three times, as a build's code places it: by algebra, which
    gives each placement a location of its own on the one shape. Under a group
    named ``row``, where one is asked.

    A solid, as a build's parts are read and as the whole files place them, and
    not the part object it was made as: that wraps a compound holding the solid
    at a location of its own, and the kernel's STEP writer drops the colour of a
    placement of such a compound without a word.
    """
    from build123d import Color, Compound, Cylinder, Pos

    peg = Cylinder(2, 10).solids()[0]
    placed = []
    for place, (name, colour) in enumerate(zip(names, colours, strict=True)):
        one = Pos(20 * place, 0, 0) * peg
        one.label = name
        if colour is not None:
            one.color = Color(*colour)
        placed.append(one)
    if row is not None:
        placed = [Compound(children=placed, label=row)]
    return Compound(children=placed, label="rack")


def test_each_placement_of_one_solid_is_drawn_in_its_own_colour(tmp_path):
    """The file holds the solid once, and a colour written on the solid is the colour
    all three are drawn in: the last one written."""
    from cadless.config import settings
    from cadless.exporters import _write_glb
    from tests.glb_bounds import glb_parts

    path = str(tmp_path / "pegs.glb")
    _write_glb(_three_pegs(), path, settings.gltf_deflection, instanced=True)

    # A colour per face drawn, so each part's are read as the set they make.
    assert [(part["name"], set(part["colours"])) for part in glb_parts(path)] == [
        ("peg 1", {_RED}),
        ("peg 2", {_BLUE}),
        ("peg 3", {None}),
    ]


def test_each_placement_of_one_solid_reads_back_from_the_step_in_its_own_colour(tmp_path):
    from cadless.exporters import _write_step
    from tests.step_occurrences import step_occurrences

    path = str(tmp_path / "pegs.step")
    _write_step(_three_pegs(), path, instanced=True)

    read = step_occurrences(path)
    assert sorted((placed["name"], placed["colour"]) for placed in read) == [
        ("peg 1", _RED),
        ("peg 2", _BLUE),
        ("peg 3", None),
    ]
    assert {placed["product_colour"] for placed in read} == {None}


def test_a_solid_whose_placements_are_one_colour_is_that_colour_itself(tmp_path):
    """A reader that takes a product's colour and no placement's still finds it."""
    from cadless.exporters import _write_step
    from tests.step_occurrences import step_occurrences

    path = str(tmp_path / "pegs.step")
    _write_step(_three_pegs(colours=(_RED, _RED, _RED)), path, instanced=True)

    assert [placed["product_colour"] for placed in step_occurrences(path)] == [_RED] * 3


def test_a_solid_placed_several_times_is_one_product_named_for_all_of_them(tmp_path):
    from cadless.exporters import _write_step
    from tests.step_occurrences import step_occurrences

    path = str(tmp_path / "pegs.step")
    _write_step(_three_pegs(), path, instanced=True)

    read = step_occurrences(path)
    assert sorted(placed["name"] for placed in read) == ["peg 1", "peg 2", "peg 3"]
    assert {placed["product"] for placed in read} == {"peg"}
    assert len({placed["definition"] for placed in read}) == 1


def test_a_solid_whose_placements_share_no_word_is_named_for_none_of_them(tmp_path):
    from cadless.exporters import _write_step
    from tests.step_occurrences import step_occurrences

    names = ("alpha", "zeta", "omega")
    path = str(tmp_path / "pegs.step")
    _write_step(_three_pegs(names=names), path, instanced=True)

    read = step_occurrences(path)
    assert sorted(placed["name"] for placed in read) == sorted(names)
    assert {placed["product"] for placed in read}.isdisjoint(names)


def test_a_group_over_placements_of_one_solid_is_named_as_it_always_was(tmp_path):
    """Only a solid placed several times is named apart from its placements."""
    from cadless.config import settings
    from cadless.exporters import _write_glb, _write_step
    from tests.glb_bounds import glb_parts
    from tests.step_occurrences import step_occurrences

    glb, step = str(tmp_path / "pegs.glb"), str(tmp_path / "pegs.step")
    _write_glb(_three_pegs(row="row"), glb, settings.gltf_deflection, instanced=True)
    _write_step(_three_pegs(row="row"), step, instanced=True)

    assert [part["above"] for part in glb_parts(glb)] == [("rack", "row")] * 3
    assert [placed["above"] for placed in step_occurrences(step)] == [("rack", "row")] * 3


def test_placements_of_one_solid_are_written_as_build123d_wrote_them_unless_asked(tmp_path):
    """A build of one part is exported as its own result, and a result may place one
    shape several times: its file stays the one it has always been."""
    from build123d import export_step as build123d_export_step

    from cadless.exporters import export_step

    ours = export_step(_three_pegs(), str(tmp_path / "ours"))
    theirs = str(tmp_path / "theirs.step")
    build123d_export_step(_three_pegs(), theirs)

    assert _step_data(ours) == _step_data(theirs)
