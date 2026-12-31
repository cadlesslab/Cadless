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


def test_the_header_a_step_is_written_with_is_the_one_the_store_takes_the_time_out_of(
    box, tmp_path
):
    # The store rewrites one field of a header it knows by its bytes; a kernel
    # that opens a STEP another way would leave every stored one dated, and
    # nothing else would say so.
    from cadless.exporters import export_step
    from cadless.solid_store import _undated

    written = Path(export_step(box, str(tmp_path))).read_bytes()

    undated = _undated(written)

    assert len(undated) == len(written)
    differing = [at for at, (a, b) in enumerate(zip(written, undated, strict=True)) if a != b]
    assert differing and differing[-1] - differing[0] < len("1970-01-01T00:00:00")
    assert undated[: undated.index(b"ENDSEC;")].count(b"'1970-01-01T00:00:00'") == 1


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
    """The whole files hold the parts where the tree has them, scaled as each part is."""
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
    meshes and colours build123d's own writer gives an ASCII-named build that
    places no solid twice."""
    from build123d import export_gltf

    from cadless.assembly_tree import build_tree
    from cadless.config import settings
    from cadless.exporters import assembly_compound, export_assembly
    from tests.glb_bounds import read_glb

    tree = build_tree(_car())
    ours = export_assembly(tree, str(tmp_path / "ours"))["assembly_glb"]
    theirs = str(tmp_path / "theirs.glb")
    assert export_gltf(
        assembly_compound(tree), theirs, binary=True, linear_deflection=settings.gltf_deflection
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
    writer gives an ASCII-named build that places no solid twice."""
    from build123d import export_step as build123d_export_step

    from cadless.assembly_tree import build_tree
    from cadless.exporters import assembly_compound, export_assembly

    tree = build_tree(_car())
    ours = export_assembly(tree, str(tmp_path / "ours"))["assembly_step"]
    theirs = str(tmp_path / "theirs.step")
    build123d_export_step(assembly_compound(tree), theirs)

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
    monkeypatch.setattr(exporters, "assembly_compound", put_together)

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
    """Never by more of a name than every placement's name holds."""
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


#: How three placements of one solid are coloured: each its own way, and two alike
#: beside one left with none. In neither is there a colour that is all three's, and
#: one painted part among several alike is the ordinary build.
_COLOURINGS = pytest.mark.parametrize(
    "colours",
    [(_RED, _BLUE, None), (_RED, _RED, None)],
    ids=["each its own", "two alike and one with none"],
)


@_COLOURINGS
def test_each_placement_of_one_solid_is_drawn_in_its_own_colour(colours, tmp_path):
    """The file holds the solid once, and a colour written on the solid is the colour
    all three are drawn in: the last one written, or the one two of them share."""
    from cadless.config import settings
    from cadless.exporters import _write_glb
    from tests.glb_bounds import glb_parts

    path = str(tmp_path / "pegs.glb")
    _write_glb(_three_pegs(colours=colours), path, settings.gltf_deflection, instanced=True)

    # A colour per face drawn, so each part's are read as the set they make.
    assert [(part["name"], set(part["colours"])) for part in glb_parts(path)] == [
        ("peg 1", {colours[0]}),
        ("peg 2", {colours[1]}),
        ("peg 3", {colours[2]}),
    ]


@_COLOURINGS
def test_each_placement_of_one_solid_reads_back_from_the_step_in_its_own_colour(colours, tmp_path):
    from cadless.exporters import _write_step
    from tests.step_occurrences import step_occurrences

    path = str(tmp_path / "pegs.step")
    _write_step(_three_pegs(colours=colours), path, instanced=True)

    read = {placed["name"]: placed for placed in step_occurrences(path)}
    assert [read[name]["colour"] for name in ("peg 1", "peg 2", "peg 3")] == list(colours)
    assert {placed["product_colour"] for placed in read.values()} == {None}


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


def _peg():
    """A shank, a round head and a hole through both: planes, cylinders and a sphere."""
    from build123d import Cylinder, Pos, Sphere

    return Cylinder(5, 20) + Pos(0, 0, 12) * Sphere(8) - Cylinder(2, 60)


def _rack(pegs=12, board=True):
    """A board, unless none is asked, and one peg placed ``pegs`` times by algebra:
    made once, so every placement is the one shape at a location of its own. The
    first is red, the second blue."""
    from build123d import Box, Color, Compound, Pos

    peg = _peg()
    placed = []
    for number in range(pegs):
        one = Pos(24 * (number % 4) - 36, 24 * (number // 4) - 24, 7) * peg
        one.label = f"peg {number + 1}"
        placed.append(one)
    for one, colour in zip(placed, (_RED, _BLUE), strict=False):
        one.color = Color(*colour)
    if board:
        under = Box(108, 84, 6)
        under.label = "board"
        placed.insert(0, under)
    return Compound(children=placed, label="rack")


def _family():
    """Three parts of one family: a disc, the disc with a hole and the disc with a
    post. The second is cut from the first and the third added to it, so the
    three share the faces the two operations left alone."""
    from build123d import Compound, Cylinder, Pos

    disc = Cylinder(30, 10)
    disc.label = "disc"
    holed = Pos(0, 80, 0) * (disc - Pos(-12, 0, 0) * Cylinder(5, 10))
    holed.label = "disc with a hole"
    posted = Pos(0, 240, 0) * (disc + Pos(0, 0, 100) * Cylinder(6, 200))
    posted.label = "disc with a post"
    return Compound(children=[disc, holed, posted], label="family")


def _key():
    """A solid no turn and no mirror maps onto itself: an angle with a hole off its
    middle. Placed wrongly, its points are off the solid by its own size."""
    from build123d import Box, Cylinder, Pos

    return Box(20, 8, 4) + Pos(-8, 0, 7) * Box(4, 8, 10) - Pos(5, 1, 0) * Cylinder(1.5, 10)


def _handed():
    """One solid with no symmetry placed the ways a build places one: at the
    identity, turned, twice at one place, and in a group that is itself placed
    twice, once turned. Red, blue and no colour at all are each given to several."""
    from build123d import Color, Compound, Pos, Rot

    key = _key()

    def placed(location, label, colour=None):
        one = location * key
        one.label = label
        if colour is not None:
            one.color = Color(*colour)
        return one

    pair = Compound(
        children=[
            placed(Pos(0, 0, 0) * Rot(0, 0, 90), "key left"),
            placed(Pos(30, 0, 0) * Rot(0, 90, 0), "key right", _BLUE),
        ],
        label="pair",
    )
    return Compound(
        children=[
            placed(Pos(0, 0, 0), "key home"),
            placed(Pos(40, 0, 0) * Rot(20, 35, 50), "key turned", _RED),
            placed(Pos(0, 40, 10), "key twin a", _BLUE),
            placed(Pos(0, 40, 10), "key twin b", _RED),
            Pos(0, 80, 0) * pair,
            Pos(0, 130, 0) * Rot(0, 0, 30) * pair,
        ],
        label="keys",
    )


def _nested():
    """One solid placed inside a group inside a group, the outer group placed twice,
    with loose parts before and between: for the parts of the inner group, where
    a part stands in the tree's list is then neither its place in its own group
    nor its place in the group above."""
    from build123d import Compound, Pos, Rot

    key = _key()

    def placed(location, label):
        one = location * key
        one.label = label
        return one

    inner = Compound(
        children=[
            placed(Pos(0, 0, 0), "inner a"),
            placed(Pos(30, 0, 0) * Rot(0, 0, 90), "inner b"),
        ],
        label="inner",
    )
    outer = Compound(
        children=[placed(Pos(0, 40, 0), "outer a"), Pos(0, 80, 0) * inner],
        label="outer",
    )
    return Compound(
        children=[
            placed(Pos(-60, 0, 0), "loose a"),
            Pos(0, 0, 0) * outer,
            placed(Pos(-60, 200, 0) * Rot(0, 90, 0), "loose b"),
            Pos(200, 0, 50) * Rot(0, 0, 45) * outer,
        ],
        label="nest",
    )


def _odd():
    """One solid placed five times: at the identity, mirrored, doubled, turned inside
    out, and turned a quarter by nine numbers that are each a few parts in ten to
    the fifteenth off, as numbers a build worked out are. Only the first and the
    last place it as one solid: the mirror and the doubling are locations that do
    more than move and turn, and the one inside out is the shape the other way
    round, though the location it is placed by only moves it."""
    from build123d import Compound, Pos, Solid
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
    from OCP.TopLoc import TopLoc_Location

    key = _key().solids()[0]

    def placed(wrapped, label):
        one = Solid(wrapped)
        one.label = label
        return one

    mirror = gp_Trsf()
    mirror.SetMirror(gp_Ax2(gp_Pnt(0, 40, 0), gp_Dir(0, 1, 0)))
    double = gp_Trsf()
    double.SetScale(gp_Pnt(60, 0, 0), 2.0)
    off = 1.0 + 3e-15
    numbers = gp_Trsf()
    numbers.SetValues(0.0, -off, 0.0, -60.0, off, 0.0, 0.0, 0.0, 0.0, 0.0, off, 0.0)
    away = Pos(0, -40, 0).wrapped
    return Compound(
        children=[
            placed(key.wrapped, "key home"),
            # ``False``: a location that is no placement is taken as it is.
            placed(key.wrapped.Moved(TopLoc_Location(mirror), False), "key mirrored"),
            placed(key.wrapped.Moved(TopLoc_Location(double), False), "key doubled"),
            placed(key.wrapped.Reversed().Moved(away), "key inside out"),
            placed(key.wrapped.Moved(TopLoc_Location(numbers)), "key by numbers"),
        ],
        label="odd",
    )


def test_parts_placing_one_solid_are_told_by_the_shape_they_share():
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare

    prepared = prepare(build_tree(_rack()), mesh=False)

    assert len(prepared.definitions) == 2
    assert prepared.owner == [0] + [1] * 12


def test_a_group_placed_twice_places_its_solids_twice():
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare

    prepared = prepare(build_tree(_handed()), mesh=False)

    assert prepared.owner == [0] * 8


def test_a_solid_copied_or_made_again_is_another_solid():
    """Only a shape placed again is one solid: a copy shares nothing with what it
    was copied from, however alike the two are."""
    import copy

    from build123d import Compound, Location, Pos

    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare

    key = _key()
    result = Compound(
        children=[
            Pos(0, 0, 0) * key,
            Pos(40, 0, 0) * key,
            key.located(Location((80, 0, 0))),
            Pos(120, 0, 0) * copy.deepcopy(key),
            Pos(160, 0, 0) * _key(),
        ]
    )

    assert prepare(build_tree(result), mesh=False).owner == [0, 0, 1, 2, 3]


def test_a_placement_that_does_more_than_move_and_turn_is_a_solid_of_its_own():
    """A mirror or a scale in a location makes another solid of the shape, and so
    does the shape turned inside out. A turn worked out in numbers is still a
    turn, though its scale is not one to the last bit."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare

    tree = build_tree(_odd())

    assert [part.name for part in tree.parts] == [
        "key home",
        "key mirrored",
        "key doubled",
        "key inside out",
        "key by numbers",
    ]
    assert prepare(tree, mesh=False).owner == [0, 1, 2, 3, 0]


def _vertex_ends(shape):
    """How many vertices ``shape`` holds, and its first and its last, read here and
    not through the exporter, so that the shapes these tests build do not lean on
    the reading they test."""
    from build123d import Vector
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_ShapeEnum
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedMapOfShape

    found = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_ShapeEnum.TopAbs_VERTEX, found)
    points = [BRep_Tool.Pnt_s(TopoDS.Vertex_s(found.FindKey(i))) for i in (1, found.Extent())]
    return found.Extent(), *(Vector(p.X(), p.Y(), p.Z()) for p in points)


def _ring():
    """One ring placed three times: at the identity, mirrored and doubled. A ring is
    one face whose two seams meet at its one vertex, and this ring has that vertex
    at its own origin."""
    from build123d import Compound, Solid
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
    from OCP.TopLoc import TopLoc_Location

    made = BRepPrimAPI_MakeTorus(10.0, 3.0).Shape()
    count, vertex, _ = _vertex_ends(made)
    assert count == 1, "the ring this test is about has one vertex"
    to_origin = gp_Trsf()
    to_origin.SetTranslation(gp_Vec(-vertex.X, -vertex.Y, -vertex.Z))
    ring = BRepBuilderAPI_Transform(made, to_origin, True).Shape()

    def placed(wrapped, label):
        one = Solid(wrapped)
        one.label = label
        return one

    mirror = gp_Trsf()
    mirror.SetMirror(gp_Ax2(gp_Pnt(40, 0, 0), gp_Dir(1, 0, 0)))
    double = gp_Trsf()
    double.SetScale(gp_Pnt(0, -100, 0), 2.0)
    return Compound(
        children=[
            placed(ring, "ring home"),
            placed(ring.Moved(TopLoc_Location(mirror), False), "ring mirrored"),
            placed(ring.Moved(TopLoc_Location(double), False), "ring doubled"),
        ],
        label="rings",
    )


def test_a_mirror_or_a_scale_is_told_by_its_location_where_no_vertex_can_tell_it():
    """Every location puts the origin at its translation, mirror or scale or neither,
    so each placement puts the ring's one vertex where moving it alone would.
    Prepared as moved and turned copies of the ring at home, the mirrored and the
    doubled ring would have that vertex in place and still be other rings in
    other places: what a location does is read from the location."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import furthest_from, shape_mesh

    tree = build_tree(_ring())
    prepared = prepare(tree, mesh=True)

    assert prepared.owner == [0, 1, 2]
    for part, meshed in zip(tree.parts, prepared.meshed, strict=True):
        assert furthest_from(part.solid.wrapped, shape_mesh(meshed.wrapped)[0]) < 1e-6, part.name


def test_a_tree_put_together_by_hand_is_prepared_part_by_part():
    """A part the tree kept no placement for is written as its bake, a solid of its own."""
    from build123d import Box, Pos

    from cadless.assembly_tree import BuildTree, PartNode
    from cadless.exporters import prepare
    from tests.mesh_figures import furthest_from, shape_mesh

    box = Pos(5, 0, 0) * Box(2, 4, 6).solids()[0]
    parts = [
        PartNode(index=index, name=f"part{index}", path=(), color=None, solid=box)
        for index in range(2)
    ]

    prepared = prepare(BuildTree(name="", parts=parts, groups=[]), mesh=True)

    assert prepared.owner == [0, 1]
    for meshed in prepared.meshed:
        assert furthest_from(box.wrapped, shape_mesh(meshed.wrapped)[0]) < 1e-6


@pytest.mark.parametrize(
    ("rows", "owner"),
    [
        ([(1, "near", "box", 5, False), (0, "far", "box", 50, False)], [0, 1]),
        ([(1, "near", "box", 5, True), (0, "far", "box", 50, True)], [0, 0]),
        (
            [
                (2, "alone", "rod", 5, True),
                (0, "twin a", "box", 50, True),
                (1, "twin b", "box", 90, True),
            ],
            [0, 1, 1],
        ),
    ],
    ids=["a solid each", "one solid placed twice", "a solid alone before one placed twice"],
)
def test_a_tree_put_together_by_hand_is_read_by_where_its_parts_stand(rows, owner, tmp_path):
    """Not by the number each part carries, which a tree made by hand need not keep
    in step with its list: a preparation and the whole files follow the list, for
    parts that are each a solid of their own, for parts that place one solid, and
    for both in one tree. No part's number is its own place, so a part read by its
    number comes out as another part, or where another part is."""
    import copy

    from build123d import Box, Cylinder, Pos

    from cadless.assembly_tree import BuildTree, PartNode
    from cadless.exporters import export_assembly, prepare
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import furthest_from, shape_mesh

    shapes = {"box": Box(2, 4, 6).solids()[0], "rod": Cylinder(3, 5).solids()[0]}
    parts = [
        PartNode(
            index=number,
            name=name,
            path=(),
            color=None,
            # The bake is a shape of its own; what was placed is the one shape.
            solid=copy.deepcopy(Pos(along, 0, 0) * shapes[shape]),
            placed=Pos(along, 0, 0) * shapes[shape] if kept else None,
            scale=1.0 if kept else None,
        )
        for number, name, shape, along, kept in rows
    ]
    tree = BuildTree(name="", parts=parts, groups=[])

    prepared = prepare(tree, mesh=True)
    drawn = glb_parts(export_assembly(tree, str(tmp_path), kinds=("glb",))["assembly_glb"])

    assert prepared.owner == owner
    assert [node["name"] for node in drawn] == [part.name for part in parts]
    for part, meshed, node in zip(parts, prepared.meshed, drawn, strict=True):
        assert furthest_from(part.solid.wrapped, shape_mesh(meshed.wrapped)[0]) < 1e-6, part.name
        assert furthest_from(part.solid.wrapped, node["points"]) <= 0.001, part.name


def test_a_part_made_by_hand_with_a_placement_and_no_scale_is_prepared_from_its_bake(tmp_path):
    """The bake is the size it is. What was placed, grown by a scale nobody gave,
    would be a part of another size where it was read at another scale than the
    files are written at. The rule for a part with no scale and the check of
    each part's solid against its placement both keep it from being written so:
    this test holds what the two give together."""
    from cadless.assembly_tree import BuildTree, PartNode, build_tree
    from cadless.exporters import export_assembly, prepare
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import furthest_from, shape_mesh

    read = build_tree(_two_keys(), scale=25.4)
    parts = [
        PartNode(
            index=part.index,
            name=part.name,
            path=part.path,
            color=part.color,
            solid=part.solid,
            placed=part.placed,
        )
        for part in read.parts
    ]
    tree = BuildTree(name=read.name, parts=parts, groups=read.groups)

    prepared = prepare(tree, mesh=True)
    drawn = glb_parts(export_assembly(tree, str(tmp_path), kinds=("glb",))["assembly_glb"])

    assert prepared.owner == [0, 1]
    for part, meshed, node in zip(parts, prepared.meshed, drawn, strict=True):
        assert furthest_from(part.solid.wrapped, shape_mesh(meshed.wrapped)[0]) < 1e-6, part.name
        assert furthest_from(part.solid.wrapped, node["points"]) <= 0.0254, part.name


def _a_box_instead(read, scale):
    from build123d import Box, Pos

    return Pos(0, 0, 30 * scale) * Box(5 * scale, 6 * scale, 7 * scale).solids()[0]


def _the_other_key_s_bake(read, scale):
    import copy

    return copy.deepcopy(read.parts[1].solid)


def _the_key_turned_about_a_corner(read, *, first: bool):
    """The part's own solid turned a quarter about an axis through its first or its
    last vertex, square to the line to the other: that vertex stays where it was
    and the other does not, whatever order the kernel holds them in."""
    from build123d import Axis, Vector

    solid = read.parts[0].solid
    _, start, end = _vertex_ends(solid.wrapped)
    pivot, other = (start, end) if first else (end, start)
    along = other - pivot
    square = along.cross(Vector(0, 0, 1))
    if square.length < 1e-6 * along.length:
        square = along.cross(Vector(1, 0, 0))
    return solid.rotate(Axis(pivot, square), 90)


def _the_key_turned_about_its_first_corner(read, scale):
    return _the_key_turned_about_a_corner(read, first=True)


def _the_key_turned_about_its_last_corner(read, scale):
    return _the_key_turned_about_a_corner(read, first=False)


def _the_key_with_another_hole(read, scale):
    """The part's own solid with a second hole drilled through it: more vertices."""
    from build123d import Cylinder, Pos

    holed = read.parts[0].solid - Pos(-5 * scale, 0, 0) * Cylinder(0.8 * scale, 10 * scale)
    return holed.solids()[0]


@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize(
    "swap",
    [
        _a_box_instead,
        _the_other_key_s_bake,
        _the_key_turned_about_its_first_corner,
        _the_key_turned_about_its_last_corner,
        _the_key_with_another_hole,
    ],
    ids=[
        "another shape",
        "the shape elsewhere",
        "the shape turned about its first corner",
        "the shape turned about its last corner",
        "the shape with another hole",
    ],
)
def test_a_part_whose_solid_was_swapped_for_another_is_prepared_from_that_one(
    swap, scale, tmp_path
):
    """A part's placement and scale are what its solid was made from, so a solid put
    in its place without them is not what they describe: the part is prepared
    from the solid it holds, and its files are of that solid. Between them the
    swaps change each of what is read of a solid: its count of vertices, its
    first vertex and its last."""
    import dataclasses

    from cadless.assembly_tree import BuildTree, build_tree
    from cadless.exporters import export_assembly, prepare
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import furthest_from, shape_mesh

    read = build_tree(_two_keys(), scale=scale)
    parts = [dataclasses.replace(read.parts[0], solid=swap(read, scale)), read.parts[1]]
    tree = BuildTree(name=read.name, parts=parts, groups=read.groups)

    prepared = prepare(tree, mesh=True)
    drawn = glb_parts(export_assembly(tree, str(tmp_path), kinds=("glb",))["assembly_glb"])

    assert prepared.owner == [0, 1]
    for part, meshed, node in zip(parts, prepared.meshed, drawn, strict=True):
        off = 1e-6 * scale
        assert furthest_from(part.solid.wrapped, shape_mesh(meshed.wrapped)[0]) < off, part.name
        assert furthest_from(part.solid.wrapped, node["points"]) <= 0.001 * scale, part.name


def test_parts_carried_into_another_tree_are_written_at_the_scale_each_was_read_at(tmp_path):
    """A part keeps what it was read from and what that was grown by, so a tree put
    together again from the parts of two trees, one read in metres and one in
    millimetres, is prepared and written as each part was baked: nothing of the
    tree they came from has to come with them."""
    from build123d import Compound, Pos

    from cadless.assembly_tree import BuildTree, build_tree
    from cadless.exporters import export_assembly, prepare
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import furthest_from, shape_mesh

    key = _key()
    small = key.scale(0.001)
    in_m = build_tree(Compound(children=[Pos(0, 0, 0) * small, Pos(0.04, 0, 0) * small]), 1000.0)
    in_mm = build_tree(Compound(children=[Pos(0, 60, 0) * key, Pos(40, 60, 0) * key]))
    parts = [*in_m.parts, *in_mm.parts]
    tree = BuildTree(name="", parts=parts, groups=[])

    prepared = prepare(tree, mesh=True)
    drawn = glb_parts(export_assembly(tree, str(tmp_path), kinds=("glb",))["assembly_glb"])

    assert prepared.owner == [0, 0, 1, 1]
    for part, meshed, node in zip(parts, prepared.meshed, drawn, strict=True):
        assert furthest_from(part.solid.wrapped, shape_mesh(meshed.wrapped)[0]) < 1e-6
        assert furthest_from(part.solid.wrapped, node["points"]) <= 0.001


def test_one_shape_read_at_two_scales_is_two_solids():
    """What the files hold is the shape grown, so the same shape grown by another
    factor is another solid to mesh and to write."""
    from build123d import Compound, Pos

    from cadless.assembly_tree import BuildTree, build_tree
    from cadless.exporters import prepare

    key = _key()
    result = Compound(children=[Pos(0, 0, 0) * key, Pos(40, 0, 0) * key])
    as_it_is, doubled = build_tree(result), build_tree(result, 2.0)
    parts = [*as_it_is.parts, *doubled.parts]

    prepared = prepare(BuildTree(name="", parts=parts, groups=[]), mesh=False)

    assert prepared.owner == [0, 0, 1, 1]


@pytest.fixture
def meshings(monkeypatch):
    """Every call of the kernel's mesher through the name the preparation calls it by."""
    from tests.mesh_figures import kernel_mesher_module

    kernel = kernel_mesher_module()
    mesher = kernel.BRepMesh_IncrementalMesh
    calls: list = []

    def counted(*args):
        calls.append(args)
        return mesher(*args)

    monkeypatch.setattr(kernel, "BRepMesh_IncrementalMesh", counted)
    return calls


def test_each_distinct_solid_is_meshed_once(meshings):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import face_meshes

    prepared = prepare(build_tree(_rack()), mesh=True)

    assert len(meshings) == 2
    assert len(prepared.meshed) == 13
    assert all(None not in face_meshes(meshed.wrapped) for meshed in prepared.meshed)


def test_nothing_is_meshed_where_no_mesh_is_asked(meshings):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import face_meshes

    prepared = prepare(build_tree(_rack()), mesh=False)

    assert meshings == []
    assert prepared.meshed is None
    assert all(set(face_meshes(solid)) == {None} for solid in prepared.definitions)


def _as_found(result) -> dict:
    """What nothing may change on a build's own shapes: the mesh each face carries, by
    the object it is, and every shape's flags, parent, label, colour and place."""
    from tests.mesh_figures import face_meshes

    def flags(wrapped) -> tuple:
        return (
            wrapped.Free(),
            wrapped.Locked(),
            wrapped.Modified(),
            wrapped.Checked(),
            wrapped.Orientable(),
            wrapped.Closed(),
        )

    nodes: list = []
    flagged: list = []

    def walk(node) -> None:
        colour = None if node.color is None else tuple(node.color)
        nodes.append((node, node.parent, node.label, colour, node.wrapped.Location()))
        flagged.append(flags(node.wrapped))
        for child in getattr(node, "children", ()) or ():
            walk(child)

    walk(result)
    flagged.extend(flags(solid.wrapped) for solid in result.solids())
    return {"nodes": nodes, "flags": flagged, "meshes": face_meshes(result.wrapped)}


def _assert_as_found(before: dict, after: dict) -> None:
    """Two readings of ``_as_found`` are of shapes nothing was done to."""
    assert after["flags"] == before["flags"]
    assert len(after["meshes"]) == len(before["meshes"])
    changed = [
        place
        for place, (was, now) in enumerate(zip(before["meshes"], after["meshes"], strict=True))
        if was is not now
    ]
    assert changed == [], "faces whose mesh was put on, taken off or cut again"
    assert len(after["nodes"]) == len(before["nodes"])
    for was, now in zip(before["nodes"], after["nodes"], strict=True):
        assert now[0] is was[0] and now[1] is was[1]
        assert now[2:4] == was[2:4]
        assert now[4].IsEqual(was[4])


@pytest.mark.parametrize("meshed_by_the_build", [False, True], ids=["bare", "meshed by the build"])
def test_a_preparation_leaves_the_build_s_own_shapes_as_it_found_them(meshed_by_the_build):
    """Nothing of the build's is meshed, has its mesh taken off or is adopted: the
    measurement reads the same shapes, and so may the build's own code."""
    from cadless.assembly_tree import build_tree
    from cadless.config import settings
    from cadless.exporters import prepare

    result = _rack(pegs=3)
    if meshed_by_the_build:
        result.children[1].mesh(settings.gltf_deflection * 4)
    tree = build_tree(result)
    before = _as_found(result)

    prepare(tree, mesh=True)

    _assert_as_found(before, _as_found(result))
    assert all(part.solid.parent is None and part.solid.wrapped.Free() for part in tree.parts)


@pytest.mark.parametrize("build", [_handed, _odd], ids=["handed", "odd"])
def test_a_preparation_leaves_the_tree_s_own_parts_bare(build):
    """They are what the measurement and every part's STEP read, the whole STEP for a
    part alone in its solid too, and what a kind that reads no mesh is handed. A
    part placed by a mirror or a scale is prepared from the tree's own bake of it,
    and from a copy of that all the same."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import face_meshes

    tree = build_tree(build())

    prepare(tree, mesh=True)

    for part in tree.parts:
        assert set(face_meshes(part.solid.wrapped)) == {None}, part.name


@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("build", [_handed, _odd], ids=["handed", "odd"])
def test_every_part_s_mesh_lies_on_the_part_as_the_tree_baked_it(build, scale):
    """Where the tree's bake is, which every other reader of the build is handed."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import furthest_from, shape_mesh

    tree = build_tree(build(), scale=scale)

    prepared = prepare(tree, mesh=True)

    for part, meshed in zip(tree.parts, prepared.meshed, strict=True):
        points, _ = shape_mesh(meshed.wrapped)
        assert furthest_from(part.solid.wrapped, points) <= 0.001 * scale, part.name


def test_a_prepared_part_has_its_placement_in_its_geometry_as_the_tree_s_has():
    """No reader of a part's file has a location to compose, whichever shape it is
    written from."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare

    prepared = prepare(build_tree(_handed()), mesh=True)

    assert all(meshed.wrapped.Location().IsIdentity() for meshed in prepared.meshed)


def test_a_build_in_metres_is_meshed_as_finely_as_the_same_build_in_millimetres():
    """The mesher's smallest size is a length in the shape's own units, so a solid a
    thousandth the size is meshed far coarser unless it is scaled first."""
    from build123d import Compound, Pos

    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import shape_mesh

    def triangles(result, scale):
        prepared = prepare(build_tree(result, scale=scale), mesh=True)
        return [len(shape_mesh(meshed.wrapped)[1]) for meshed in prepared.meshed]

    peg = _peg()
    small = peg.scale(0.001)
    in_mm = triangles(Compound(children=[Pos(0, 0, 0) * peg, Pos(30, 0, 0) * peg]), 1.0)
    in_m = triangles(Compound(children=[Pos(0, 0, 0) * small, Pos(0.03, 0, 0) * small]), 1000.0)

    assert in_m == pytest.approx(in_mm, rel=0.02)
    assert min(in_mm) > 1000  # fine enough that a coarse mesh is far off


def test_a_solid_the_mesher_leaves_bare_fails_the_preparation_naming_the_part(monkeypatch):
    """A file with a face missing is not a file of the part."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import kernel_mesher_module

    monkeypatch.setattr(kernel_mesher_module(), "BRepMesh_IncrementalMesh", lambda *args: None)

    with pytest.raises(RuntimeError, match="^board: "):
        prepare(build_tree(_rack(pegs=2)), mesh=True)


def test_one_face_the_mesher_leaves_bare_fails_the_preparation_naming_the_part(monkeypatch):
    """One face among meshed ones is the case there is: a mesher gives up on a face,
    not on a solid. The part named is the first that places the solid, which is
    not the part that stands at the solid's own number once a solid before it is
    placed twice."""
    from build123d import Box, Compound, Pos, Sphere

    from cadless.assembly_tree import build_tree
    from cadless.exporters import prepare
    from tests.mesh_figures import kernel_mesher_module, strip_a_face

    ball = Sphere(4).solids()[0]
    named = {"board": Box(40, 40, 2), "ball 1": Pos(0, 0, 9) * ball, "ball 2": Pos(15, 0, 9) * ball}
    named["peg"] = Pos(-15, 0, 9) * _peg()
    for name, shape in named.items():
        shape.label = name
    tree = build_tree(Compound(children=list(named.values())))
    assert [part.name for part in tree.parts] == ["board", "ball 1", "ball 2", "peg"]

    kernel = kernel_mesher_module()
    mesher = kernel.BRepMesh_IncrementalMesh
    cut: list = []

    def gives_up_on_a_face_of_the_third(shape, *args):
        made = mesher(shape, *args)
        cut.append(shape)
        if len(cut) == 3:
            strip_a_face(shape)
        return made

    monkeypatch.setattr(kernel, "BRepMesh_IncrementalMesh", gives_up_on_a_face_of_the_third)

    with pytest.raises(RuntimeError, match="^peg: "):
        prepare(tree, mesh=True)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_no_writer_starts_the_mesher_on_a_part_that_carries_its_mesh(scale, tmp_path, monkeypatch):
    """Nor takes the mesh off it: every kind of a part is written from the one mesh,
    in whatever order the kinds are written. At a thousand times the size too,
    where a writer left to judge the mesh finds every one too coarse."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import EXPORTERS, MESHED_KINDS, prepare
    from tests.mesh_figures import face_meshes, mesher_holders

    prepared = prepare(build_tree(_rack(pegs=3), scale=scale), mesh=True)
    before = [face_meshes(part.wrapped) for part in prepared.meshed]

    def started(*args):
        raise AssertionError("a writer started the mesher")

    for module in mesher_holders():
        monkeypatch.setattr(module, "BRepMesh_IncrementalMesh", started)

    for kind in MESHED_KINDS:
        for index, part in enumerate(prepared.meshed):
            assert os.path.getsize(EXPORTERS[kind](part, str(tmp_path), f"model_p{index}")) > 0

    after = [face_meshes(part.wrapped) for part in prepared.meshed]
    for index, (was, now) in enumerate(zip(before, after, strict=True)):
        assert len(now) == len(was)
        assert all(a is b for a, b in zip(was, now, strict=True)), f"part {index}"


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_each_mesh_kind_draws_a_prepared_part_where_the_tree_s_part_is(scale, tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_glb, export_obj, export_stl, prepare
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import furthest_from, obj_mesh, shape_mesh, stl_mesh

    tree = build_tree(_handed(), scale=scale)
    prepared = prepare(tree, mesh=True)

    for part, meshed in zip(tree.parts, prepared.meshed, strict=True):
        name = f"model_p{part.index}"
        carried = len(shape_mesh(meshed.wrapped)[1])
        (drawn,) = glb_parts(export_glb(meshed, str(tmp_path), name))
        stl = stl_mesh(export_stl(meshed, str(tmp_path), name))
        obj = obj_mesh(export_obj(meshed, str(tmp_path), name))
        assert (len(stl[1]), len(obj[1])) == (carried, carried), part.name
        # A wide bar for the GLB, which holds metres in single precision. The
        # OBJ holds six digits of a coordinate, half a thousandth of a unit for
        # one in the hundreds, so its bar stands only while the fixture stays
        # under a thousand units from the origin.
        for points, off in ((drawn["points"], 0.01), (stl[0], 0.001), (obj[0], 0.001)):
            assert furthest_from(part.solid.wrapped, points) <= off * scale, part.name


def test_parts_that_share_faces_are_each_written_closed_at_the_export_scale(tmp_path):
    """Scaled, and cut from and added to one another: each part's stl is closed, the
    right way out and of the part's own volume. Meshed as the build's own shapes
    in turn, with the mesh carried through the scale and judged again by the
    writer, they opened along the faces they share."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_stl, prepare
    from tests.mesh_figures import open_edges, signed_volume, stl_mesh, volume_of

    tree = build_tree(_family(), scale=1000.0)
    prepared = prepare(tree, mesh=True)

    for part, meshed in zip(tree.parts, prepared.meshed, strict=True):
        mesh = stl_mesh(export_stl(meshed, str(tmp_path), f"model_p{part.index}"))
        assert open_edges(mesh) == 0, part.name
        assert signed_volume(mesh) == pytest.approx(volume_of(part.solid.wrapped), rel=0.01)


@pytest.mark.parametrize("scale", [1.0, 1000.0])
def test_a_part_placed_by_a_mirror_or_a_scale_is_written_as_the_solid_it_is(scale, tmp_path):
    """Closed, the right way out and of its own size: the mirror and the scale are in
    the part's geometry, not carried over onto a mesh made without them."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_obj, export_stl, prepare
    from tests.mesh_figures import obj_mesh, open_edges, signed_volume, stl_mesh, volume_of

    tree = build_tree(_odd(), scale=scale)
    prepared = prepare(tree, mesh=True)

    for index in (1, 2):
        part, meshed = tree.parts[index], prepared.meshed[index]
        volume = volume_of(part.solid.wrapped)
        assert volume > 0
        written = (
            stl_mesh(export_stl(meshed, str(tmp_path), f"model_p{index}")),
            obj_mesh(export_obj(meshed, str(tmp_path), f"model_p{index}")),
        )
        for mesh in written:
            assert open_edges(mesh) == 0, part.name
            assert signed_volume(mesh) == pytest.approx(volume, rel=0.01), part.name


def _ball_beside_a_box():
    """A ball where it was made, large enough that a length could decide how it is
    cut, and a small box beside it so that the build has several parts."""
    from build123d import Box, Compound, Pos, Sphere

    return Compound(children=[Sphere(300), Pos(900, 0, 0) * Box(1, 1, 1)])


@pytest.mark.parametrize(
    "build", [lambda: _rack(pegs=2), _ball_beside_a_box], ids=["a board", "a large ball"]
)
def test_an_unmoved_part_is_written_as_it_was_from_the_tree_s_own_part(build, tmp_path):
    """The same triangles in the same order, to the byte: a part where its script made
    it keeps the stl and the obj it has always had. A flat part is cut the same
    however the mesher is asked; a curved one only while the preparation asks it
    what the writers it stands in for asked."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import EXPORTERS, prepare

    as_before = build_tree(build()).parts[0].solid
    prepared = prepare(build_tree(build()), mesh=True)

    for kind in ("stl", "obj"):
        before = Path(EXPORTERS[kind](as_before, str(tmp_path / "before"))).read_bytes()
        now = Path(EXPORTERS[kind](prepared.meshed[0], str(tmp_path / "now"))).read_bytes()
        assert now == before, kind


def test_a_part_s_files_do_not_turn_on_how_often_its_solid_is_placed(tmp_path):
    """A solid placed once is meshed as one placed twelve times is, so adding a second
    placement to a build changes no file of the first."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import EXPORTERS, MESHED_KINDS, prepare

    once = prepare(build_tree(_rack(pegs=1)), mesh=True)
    often = prepare(build_tree(_rack(pegs=12)), mesh=True)

    for kind in MESHED_KINDS:
        alone = Path(EXPORTERS[kind](once.meshed[1], str(tmp_path / "once"))).read_bytes()
        among = Path(EXPORTERS[kind](often.meshed[1], str(tmp_path / "often"))).read_bytes()
        assert among == alone, kind


def test_a_copy_of_a_prepared_part_is_written_as_any_shape_handed_bare_is(tmp_path, monkeypatch):
    """A copy keeps what was noted on the part and not its mesh, so the note alone
    does not say a part can be written as it is."""
    import copy

    from build123d import exporters3d

    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_stl, prepare
    from tests.mesh_figures import open_edges, signed_volume, stl_mesh, volume_of

    copied = copy.deepcopy(prepare(build_tree(_rack(pegs=1)), mesh=True).meshed[1])
    mesher = exporters3d.BRepMesh_IncrementalMesh
    started: list = []

    def counted(*args):
        started.append(args)
        return mesher(*args)

    monkeypatch.setattr(exporters3d, "BRepMesh_IncrementalMesh", counted)

    mesh = stl_mesh(export_stl(copied, str(tmp_path)))

    assert len(started) == 1
    assert open_edges(mesh) == 0
    assert signed_volume(mesh) == pytest.approx(volume_of(copied.wrapped), rel=0.01)


@pytest.mark.parametrize("kind", ["glb", "stl", "obj"])
def test_a_shape_meshed_by_anyone_else_is_meshed_for_its_file_as_it_always_was(kind, tmp_path):
    """Only a mesh ``prepare`` made is written as it is found. A mesh a shape came
    with was cut for something else, at a fineness nobody chose for the file."""
    from cadless.exporters import EXPORTERS
    from tests.mesh_figures import face_meshes

    peg = _peg()
    peg.mesh(4.0, 1.0)
    came_with = face_meshes(peg.wrapped)
    assert None not in came_with

    EXPORTERS[kind](peg, str(tmp_path))

    left = face_meshes(peg.wrapped)
    assert any(now is not was for was, now in zip(came_with, left, strict=True))


def _two_keys():
    """One solid placed twice, with a hole whose rim a finer mesh cuts in more pieces."""
    from build123d import Compound, Pos

    key = _key()
    return Compound(children=[Pos(0, 0, 0) * key, Pos(40, 0, 0) * key])


#: Each mesh kind with the name its exporter takes a fineness under.
_ASKED_AS = [("glb", "deflection"), ("glb", "angular"), ("stl", "tolerance"), ("obj", "tolerance")]
#: Each fineness asked for, well finer than the one a part carries: a length cut
#: at a ten-thousandth, an angle at a tenth of its default.
_FINER = {"deflection": 0.0001, "angular": 0.01, "tolerance": 0.0001}


def _mesh_size(kind: str, path: str) -> int:
    """How much mesh a file of ``kind`` holds: its triangles, or for a glb its points."""
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import obj_mesh, stl_mesh

    if kind == "glb":
        return sum(len(part["points"]) for part in glb_parts(path))
    return len((stl_mesh if kind == "stl" else obj_mesh)(path)[1])


@pytest.mark.parametrize(("kind", "asked"), _ASKED_AS)
def test_a_fineness_asked_of_a_prepared_part_is_cut_for_it(kind, asked, tmp_path):
    """A part carries the mesh every file of a run is written at. Asked for a finer
    one, a writer cuts it, as it does for any shape."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import EXPORTERS, prepare

    part = prepare(build_tree(_two_keys()), mesh=True).meshed[0]

    as_carried = _mesh_size(kind, EXPORTERS[kind](part, str(tmp_path / "carried")))
    # Fine enough that the hole's rim is cut into more segments than it carries.
    finer = _mesh_size(
        kind, EXPORTERS[kind](part, str(tmp_path / "finer"), **{asked: _FINER[asked]})
    )

    assert finer > as_carried


@pytest.mark.parametrize(("kind", "asked"), _ASKED_AS)
def test_a_fineness_asked_of_a_prepared_part_leaves_the_mesh_it_carries(kind, asked, tmp_path):
    """That mesh is what every file written after this one is written from, the
    whole glb among them: a writer asked for a fineness of its own cuts it on a
    copy, and neither cuts the part's mesh again nor takes it off."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import EXPORTERS, prepare
    from tests.mesh_figures import face_meshes

    part = prepare(build_tree(_two_keys()), mesh=True).meshed[0]
    carried = face_meshes(part.wrapped)

    EXPORTERS[kind](part, str(tmp_path), **{asked: _FINER[asked]})

    left = face_meshes(part.wrapped)
    assert len(left) == len(carried)
    assert all(now is was for was, now in zip(carried, left, strict=True))


@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize(
    ("kind", "asked"),
    [*_ASKED_AS, ("glb", None), ("stl", None), ("obj", None)],
    ids=["glb finer", "glb finer angle", "stl finer", "obj finer", "glb", "stl", "obj"],
)
def test_prepared_parts_held_as_children_of_a_caller_s_shape_keep_the_mesh_they_carry(
    kind, asked, scale, tmp_path
):
    """The shape is nobody's prepared part, so its file is meshed for it like any
    other's, and the glb writer takes that mesh off again: on a copy, because the
    faces it would mesh and clean are the parts' own. With no fineness asked
    too, where a mesher left to judge a turned part's mesh cuts it again, and
    beside a shape of the caller's own that carries no mesh."""
    from build123d import Box, Compound, Pos, Rot

    from cadless.assembly_tree import build_tree
    from cadless.exporters import EXPORTERS, prepare
    from tests.mesh_figures import face_meshes

    key = _key()
    pair = Compound(children=[Pos(0, 0, 0) * key, Pos(40, 0, 0) * Rot(20, 35, 50) * key])
    parts = prepare(build_tree(pair, scale=scale), mesh=True).meshed
    carried = [face_meshes(part.wrapped) for part in parts]
    theirs = Compound(children=[*parts, Pos(0, 0, 60 * scale) * Box(3, 3, 3)])

    fineness = {} if asked is None else {asked: _FINER[asked]}
    path = EXPORTERS[kind](theirs, str(tmp_path), **fineness)

    assert os.path.getsize(path) > 0
    for part, was in zip(parts, carried, strict=True):
        assert all(now is mesh for mesh, now in zip(was, face_meshes(part.wrapped), strict=True))


def test_a_prepared_part_given_a_location_is_drawn_there_and_keeps_its_mesh(tmp_path):
    """It is written as any located shape is, from a copy under a holder that takes
    the turn to Y up: the copy carries no mesh and is cut one, and the part's own
    is still on it for the files written after. Moved off the axis that turn is
    about, and turned, so that a location written with the turn on the wrong
    side of it is drawn somewhere else."""
    from build123d import Pos, Rot

    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_glb, prepare
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import face_meshes, furthest_from

    tree = build_tree(_two_keys())
    part = prepare(tree, mesh=True).meshed[0]
    carried = face_meshes(part.wrapped)
    part.location = Pos(10, 100, 50) * Rot(0, 0, 30)

    (drawn,) = glb_parts(export_glb(part, str(tmp_path)))

    there = tree.parts[0].solid.moved(Pos(10, 100, 50) * Rot(0, 0, 30))
    assert furthest_from(there.wrapped, drawn["points"]) <= 0.01
    assert all(now is was for was, now in zip(carried, face_meshes(part.wrapped), strict=True))


def test_the_whole_glb_holds_each_distinct_solid_s_data_once(tmp_path):
    """Thirteen parts drawn, each peg under its own name and in its own colour, from
    the data of one board and one peg."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly, export_glb, prepare
    from tests.glb_bounds import glb_parts, read_glb

    tree = build_tree(_rack())
    whole = export_assembly(tree, str(tmp_path), kinds=("glb",))["assembly_glb"]

    board, *pegs = glb_parts(whole)
    assert [peg["name"] for peg in pegs] == [f"peg {number}" for number in range(1, 13)]
    assert [set(peg["colours"]) for peg in pegs[:3]] == [{_RED}, {_BLUE}, {None}]
    assert len({tuple(peg["accessors"]) for peg in pegs}) == 1
    assert set(board["accessors"]).isdisjoint(pegs[0]["accessors"])
    prepared = prepare(tree, mesh=True)
    apart = sum(
        len(read_glb(export_glb(prepared.meshed[index], str(tmp_path), f"part{index}"))[1])
        for index in (0, 1)
    )
    assert len(read_glb(whole)[1]) <= apart


def test_the_whole_step_defines_each_distinct_solid_once(tmp_path):
    """And places the peg twelve times, each placement under its own name and colour,
    as one product named for all of them."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.step_occurrences import step_occurrences, step_solid_definitions

    whole = export_assembly(build_tree(_rack()), str(tmp_path), kinds=("step",))["assembly_step"]

    assert step_solid_definitions(whole) == 2
    placed = {one["name"]: one for one in step_occurrences(whole)}
    assert sorted(placed) == sorted(["board", *(f"peg {number}" for number in range(1, 13))])
    pegs = [placed[f"peg {number}"] for number in range(1, 13)]
    assert {peg["product"] for peg in pegs} == {"peg"}
    assert len({peg["definition"] for peg in pegs}) == 1
    assert [peg["colour"] for peg in pegs[:3]] == [_RED, _BLUE, None]
    assert {peg["product_colour"] for peg in pegs} == {None}
    assert placed["board"]["product"] == "board"


def test_twelve_placements_of_one_solid_weigh_little_more_than_one(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly, export_glb, prepare
    from tests.step_occurrences import step_occurrences, step_solid_definitions

    tree = build_tree(_rack(board=False))
    paths = export_assembly(tree, str(tmp_path))

    one = export_glb(prepare(tree, mesh=True).meshed[0], str(tmp_path), "one")
    assert os.path.getsize(paths["assembly_glb"]) <= 1.1 * os.path.getsize(one)
    assert step_solid_definitions(paths["assembly_step"]) == 1
    assert len(step_occurrences(paths["assembly_step"])) == 12


@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("build", [_handed, _odd, _nested], ids=["handed", "odd", "nested"])
def test_the_whole_glb_draws_each_part_where_it_is_under_its_name_and_colour(
    build, scale, tmp_path
):
    """The parts are told apart by their place among the nodes that draw a mesh, so the
    i-th of them is the i-th part: its name, its colour, and its mesh on the part
    as the tree baked it."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.glb_bounds import glb_parts
    from tests.mesh_figures import furthest_from

    tree = build_tree(build(), scale=scale)
    whole = export_assembly(tree, str(tmp_path), kinds=("glb",))["assembly_glb"]

    drawn = glb_parts(whole)
    assert [node["name"] for node in drawn] == [part.name for part in tree.parts]
    for part, node in zip(tree.parts, drawn, strict=True):
        assert set(node["colours"]) == {part.color}, part.name
        assert furthest_from(part.solid.wrapped, node["points"]) <= 0.001 * scale, part.name


@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("build", [_handed, _odd, _nested], ids=["handed", "odd", "nested"])
def test_the_whole_step_places_each_part_where_it_is_under_its_name_and_colour(
    build, scale, tmp_path
):
    """Read back by the kernel, every part is a placement at the part's own place,
    with the part's name and colour. Two parts can share a name, and two can share
    a place, so a part is found by both. A placement's place is told by points
    all over its skin, cut for the purpose: its corners alone lie on the part's
    mirror image as well."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.mesh_figures import cut_points, furthest_from
    from tests.step_occurrences import step_occurrences

    tree = build_tree(build(), scale=scale)
    whole = export_assembly(tree, str(tmp_path), kinds=("step",))["assembly_step"]

    unclaimed = step_occurrences(whole)
    assert len(unclaimed) == len(tree.parts)
    for one in unclaimed:
        one["points"] = cut_points(one["shape"])
    for part in tree.parts:
        found = [
            one
            for one in unclaimed
            if one["name"] == part.name
            and furthest_from(part.solid.wrapped, one["points"]) <= 0.001 * scale
        ]
        assert found, f"{part.name} is not where part {part.index} is"
        unclaimed.remove(found[0])
        own, of_the_product = found[0]["colour"], found[0]["product_colour"]
        assert (own if own is not None else of_the_product) == part.color, part.name


def test_a_build_with_no_solid_placed_twice_writes_the_whole_step_it_always_wrote(tmp_path):
    """Each part as a product of its own in the world frame, at the export scale."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import _write_step, assembly_compound, export_assembly

    tree = build_tree(_car(), scale=2.0)
    ours = export_assembly(tree, str(tmp_path), kinds=("step",))["assembly_step"]
    before = str(tmp_path / "before.step")
    _write_step(assembly_compound(tree), before)

    assert _step_data(ours) == _step_data(before)


def test_writing_the_whole_files_leaves_the_tree_and_the_build_as_they_were(tmp_path):
    """The tree's parts are read again by whoever holds the tree, and the build's
    shapes by the build: neither is adopted, frozen, named, coloured or meshed."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly
    from tests.mesh_figures import face_meshes

    result = _rack(pegs=3)
    tree = build_tree(result)
    before = _as_found(result)

    export_assembly(tree, str(tmp_path))

    _assert_as_found(before, _as_found(result))
    for part in tree.parts:
        solid = part.solid
        assert solid.parent is None and solid.wrapped.Free(), part.name
        assert (solid.label, solid.color) == ("", None), part.name
        assert set(face_meshes(solid.wrapped)) == {None}, part.name


@pytest.mark.parametrize("scale", [1.0, 1000.0])
@pytest.mark.parametrize("build", [_handed, _odd], ids=["handed", "odd"])
def test_writing_the_whole_files_leaves_a_preparation_handed_in_as_it_was(
    build, scale, tmp_path, monkeypatch
):
    """A run writes its part files and its whole files from one preparation, in
    either order: the whole files start no mesher, by any name, and leave each part
    of it unparented, unnamed, uncoloured and carrying the mesh it had, and each
    solid's mesh as it was. At a thousand times the size too, where a writer left
    to judge a mesh it is handed finds every one too coarse and cuts it again."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly, prepare
    from tests.mesh_figures import face_meshes, mesher_holders

    tree = build_tree(build(), scale=scale)
    prepared = prepare(tree, mesh=True)
    carried = [face_meshes(part.wrapped) for part in prepared.meshed]
    cut = [face_meshes(solid) for solid in prepared.definitions]

    def started(*args):
        raise AssertionError("the whole files started the mesher")

    for module in mesher_holders():
        monkeypatch.setattr(module, "BRepMesh_IncrementalMesh", started)

    export_assembly(tree, str(tmp_path), prepared=prepared)

    for part, was in zip(prepared.meshed, carried, strict=True):
        assert part.parent is None and (part.label, part.color) == ("", None)
        assert all(a is b for a, b in zip(was, face_meshes(part.wrapped), strict=True))
    for solid, was in zip(prepared.definitions, cut, strict=True):
        assert all(a is b for a, b in zip(was, face_meshes(solid), strict=True))


@pytest.mark.parametrize(
    ("kinds", "cut"),
    [(None, 2), (("glb",), 2), (("step",), 0)],
    ids=["both files", "the glb alone", "the step alone"],
)
def test_the_whole_files_alone_cut_each_distinct_solid_s_mesh_once(kinds, cut, tmp_path, meshings):
    """Handed only a tree, the whole files are written from one preparation of their
    own, and a mesh is cut only where a file reads one."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly

    export_assembly(build_tree(_rack()), str(tmp_path), kinds)

    assert len(meshings) == cut


def test_a_preparation_made_from_another_tree_is_refused(tmp_path):
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly, prepare

    other = prepare(build_tree(_rack(pegs=3)), mesh=True)

    with pytest.raises(ValueError, match="another tree"):
        export_assembly(build_tree(_rack(pegs=3)), str(tmp_path), prepared=other)


def test_a_preparation_with_no_mesh_is_not_what_the_whole_glb_is_written_from(tmp_path):
    """A run asked for the step alone prepares without a mesh; the same preparation
    handed on for a glb is made again rather than written from."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import assembly_compound, export_assembly, prepare
    from tests.glb_bounds import glb_parts

    tree = build_tree(_rack(pegs=3))
    bare = prepare(tree, mesh=False)

    whole = export_assembly(tree, str(tmp_path), prepared=bare)["assembly_glb"]

    assert all(part["points"] for part in glb_parts(whole))
    with pytest.raises(ValueError, match="no mesh"):
        assembly_compound(tree, bare, meshed=True)


@pytest.mark.parametrize(
    ("lost", "named"),
    [
        (lambda prepared: prepared.meshed[0].wrapped, "board"),
        (lambda prepared: prepared.definitions[1], "peg 1"),
        (lambda prepared: prepared.meshed[2].wrapped, "peg 2"),
    ],
    ids=[
        "a part alone in its solid",
        "a solid several parts place",
        "a part whose solid other parts place too",
    ],
)
def test_a_whole_glb_is_not_written_with_a_face_left_out(lost, named, tmp_path):
    """A face whose mesh is gone from the preparation would be drawn as nothing in a
    file returned as the whole. Gone from a part whose solid other parts place
    too, it is not what the whole is drawn from, but it is what that part's own
    files of a mesh kind are, which are cut anew where it is missing and then
    agree with the whole no longer. Either way the export fails naming the part.
    One face is enough, the others still meshed."""
    from cadless.assembly_tree import build_tree
    from cadless.exporters import export_assembly, prepare
    from tests.mesh_figures import strip_a_face

    tree = build_tree(_rack(pegs=3))
    prepared = prepare(tree, mesh=True)
    strip_a_face(lost(prepared))

    with pytest.raises(RuntimeError, match=f"{named}: "):
        export_assembly(tree, str(tmp_path), prepared=prepared)
    assert list(tmp_path.iterdir()) == []
