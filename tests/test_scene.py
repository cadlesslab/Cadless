"""A version's scene document, its meshes served by key, and each assembly's merged coarse mesh."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import struct
import sys

import anyio
import pytest
from fastapi.testclient import TestClient

from backend import version_solid
from backend.app import create_app
from cadless import scene_mesh
from cadless.config import settings
from cadless.identity import Principal, register_principal_resolver, unregister_principal_resolver
from cadless.item_key import helpers_called, part_key, toolchain_identity
from cadless.members import build_nodes
from cadless.solid_store import LEVELS, Measured, Measurement, Mesh, SolidRefused, SolidStore
from cadless.store import Store
from tests.kit_helpers import placing

A, B = "user-a", "user-b"
CODE = 'params = {"w": 10.0}\nresult = Box(params["w"], 1, 1)\n'
PARAMS = {"w": 10.0}
TYPES = {"w": "float"}
#: The size, in millimetres, of the triangle each solid's meshes draw.
_SIZES = {b"body": 10.0, b"wheel": 2.0}
_CAR = [
    placing("body", 0),
    placing("wheel", 1, ("axle",), (0,), at=(0.0, 5.0, 0.0)),
    placing("wheel", 1, ("axle",), (0,), at=(0.0, -5.0, 0.0)),
]
_SOLIDS = (b"body", b"wheel")
_CAR_PARTS = [
    {"index": n, "name": part["name"], "path": part["path"], "color": part["color"]}
    for n, part in enumerate(_CAR)
]


def _elsewhere(helpers: frozenset[str] = frozenset()) -> str:
    return ";".join(["build123d=build123d==0.0.1", *toolchain_identity(helpers).split(";")[1:]])


BUILT_ON = _elsewhere(helpers_called(CODE))


def _triangle_document(size: float) -> tuple[dict, bytes]:
    """The JSON and binary of one triangle, ``(0,0,0)``, ``(size,0,0)``, ``(0,0,size)`` in
    millimetres, Z up, written as the kernel's writer writes a solid's: in metres,
    under a root node that turns Z up to Y up."""
    m = size / 1000.0
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"children": [1], "rotation": [-0.7071067811865476, 0, 0, 0.7071067811865476]},
            {"mesh": 0},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [m, 0, m],
            },
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
        ],
        "buffers": [{"byteLength": 48}],
    }
    return document, struct.pack("<9f", 0, 0, 0, m, 0, 0, 0, 0, m) + struct.pack("<3I", 0, 1, 2)


def _glb(document: dict | bytes, binary: bytes) -> bytes:
    text = document if isinstance(document, bytes) else json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    total = 12 + 8 + len(text) + 8 + len(binary)
    return b"".join(
        [
            struct.pack("<4sII", b"glTF", 2, total),
            struct.pack("<II", len(text), 0x4E4F534A),
            text,
            struct.pack("<II", len(binary), 0x004E4942),
            binary,
        ]
    )


def _triangle_glb(size: float) -> bytes:
    return _glb(*_triangle_document(size))


#: How much larger each finer level's triangle is than the coarsest's: so each
#: level's file is bytes of its own, the same length, and the boxes, read from
#: the coarsest, are the solid's own size.
_FINER = {0: 1.0, 1: 0.5, 2: 0.0}


@pytest.fixture(autouse=True)
def _setting(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    unregister_principal_resolver()
    register_principal_resolver(lambda request: Principal(request.headers.get("x-who", A)))
    yield
    unregister_principal_resolver()


@pytest.fixture
def store(tmp_path):
    made = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(made.init())
    return made


@pytest.fixture
def solids(tmp_path, monkeypatch):
    """A store measuring by a stand-in that writes each solid's triangle at every level."""

    def measure(solid, into):
        meshes = []
        for level, file in enumerate(LEVELS):
            written = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=into)
            with open(written, "wb") as out:
                out.write(_triangle_glb(_SIZES[solid] + _FINER[level]))
            meshes.append(Mesh(level, file, 0.1 * (level + 1), 0.1, 1, "stand-in"))
        return Measurement(Measured(1.0, (10.0, 10.0, 10.0), True), tuple(meshes))

    made = SolidStore(
        tmp_path / "data" / "solids",
        staging_root=tmp_path / "data" / "worker-staging",
        cap=1 << 23,  # room for a coarse mesh as large as the largest part measured
        measure=measure,
        toolchain=_elsewhere,
    )
    monkeypatch.setattr(SolidStore, "for_settings", classmethod(lambda cls, config=None: made))
    monkeypatch.setattr(
        version_solid, "settings", settings.model_copy(update={"worker_url": "http://w.invalid"})
    )
    return made


def _kept(store, solids, tmp_path, owner, name="car", export_scale=None, unverified_copy=False):
    """A version of ``owner``'s built as the car, its tree kept; the version."""

    async def go():
        project = await store.create_project(name, owner=owner)
        version = await store.add_version(
            project.id,
            "a car",
            CODE,
            True,
            parts=_CAR_PARTS,
            owner=owner,
            export_scale=export_scale,
            unverified_copy=unverified_copy,
        )
        sources = []
        for n, data in enumerate(_SOLIDS):
            source = tmp_path / owner / f"part{n}"
            source.mkdir(parents=True)
            (source / "solid.brep").write_bytes(data)
            sources.append(source)
        await store.keep_version_tree(
            version.id,
            solids,
            sources,
            _CAR,
            recipe=CODE,
            params=PARAMS,
            types=TYPES,
            built_on=BUILT_ON,
            owner=owner,
        )
        return version

    return asyncio.run(go())


def _flat(box) -> list[float]:
    return [v for corner in box for v in corner]


def _keys(solids):
    leaf = solids.key_of(CODE, PARAMS, TYPES)[0]
    parts = [part_key(leaf, n) for n in range(len(_SOLIDS))]
    return parts, build_nodes(_CAR, parts)


def test_a_nested_version_s_scene_lists_each_solid_once_and_each_placement_as_a_node(
    store, solids, tmp_path
):
    version = _kept(store, solids, tmp_path, A)
    (body, wheel), built = _keys(solids)
    [axle] = [node.key for node in built.nodes if node.key != built.root]

    with TestClient(create_app(store=store)) as client:
        scene = client.get(f"/versions/{version.id}/scene").json()

    assert (scene["scene"], scene["unit"], scene["up"], scene["root"]) == (1, "mm", "z", 0)
    assert scene["scale"] == 1.0
    assert sorted(scene["items"]) == sorted([built.root, body, wheel, axle])
    kinds = {key: item["kind"] for key, item in scene["items"].items()}
    assert kinds == {built.root: "assembly", axle: "assembly", body: "leaf", wheel: "leaf"}
    nodes = scene["nodes"]
    assert [(n["item"], n["name"]) for n in nodes] == [
        (built.root, "car"),
        (body, "body"),
        (axle, "axle"),
        (wheel, "wheel"),
        (wheel, "wheel"),
    ]
    assert nodes[0]["children"] == [1, 2] and nodes[2]["children"] == [3, 4]
    assert "m" not in nodes[0]
    # Column-major: the move is the last column's first three numbers.
    assert [n["m"][12:15] for n in nodes[3:]] == [[0.0, 5.0, 0.0], [0.0, -5.0, 0.0]]
    assert scene["items"][body]["bbox"] == [[0.0, 0.0, 0.0], [10.0, 0.0, 10.0]]
    assert scene["items"][axle]["bbox"] == [[0.0, -5.0, 0.0], [2.0, 5.0, 2.0]]
    assert sorted(scene["items"][wheel]["mesh"]) == ["lod0", "lod1", "lod2"]


def test_a_scene_says_the_scale_its_build_s_units_take_to_millimetres(store, solids, tmp_path):
    # A build written in metres keeps its solids, and so their meshes and
    # placements, in metres: the scene says so rather than calling them millimetres.
    version = _kept(store, solids, tmp_path, A, export_scale=1000.0)

    with TestClient(create_app(store=store)) as client:
        scene = client.get(f"/versions/{version.id}/scene").json()

    assert (scene["unit"], scene["scale"]) == ("mm", 1000.0)


def test_a_mesh_fetched_by_key_is_the_same_bytes_from_every_version_and_project_holding_it(
    store, solids, tmp_path
):
    _kept(store, solids, tmp_path, A, name="mine")
    _kept(store, solids, tmp_path, B, name="theirs")
    (_body, wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        fetched = [
            client.get(f"/meshes/{wheel}/{lod}.glb", headers={"x-who": who})
            for who in (A, B)
            for lod in ("lod0", "lod2")
        ]

    assert [r.status_code for r in fetched] == [200] * 4
    wheel_lod0, wheel_lod2 = (_triangle_glb(_SIZES[b"wheel"] + _FINER[n]) for n in (0, 2))
    assert [r.content for r in fetched] == [wheel_lod0, wheel_lod2] * 2
    assert fetched[0].headers["content-type"] == "model/gltf-binary"


def test_each_assembly_item_has_one_merged_coarse_mesh_placing_its_members(store, solids, tmp_path):
    version = _kept(store, solids, tmp_path, A)
    _parts, built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        scene = client.get(f"/versions/{version.id}/scene").json()
        merged = {key: client.get(f"/meshes/{key}/lod2.glb") for key in scene["items"]}

    assemblies = [k for k, item in scene["items"].items() if item["kind"] == "assembly"]
    assert [scene["items"][k]["mesh"].keys() for k in assemblies] == [{"lod2"}] * 2
    root = merged[built.root]
    assert root.status_code == 200
    assert _flat(scene_mesh.bounds(root.content)) == pytest.approx(
        _flat(((0.0, -5.0, 0.0), (10.0, 5.0, 10.0))), abs=1e-5
    )
    # One mesh, one primitive, every member's triangle in it.
    document = json.loads(root.content[20 : 20 + struct.unpack_from("<I", root.content, 12)[0]])
    assert len(document["meshes"]) == 1 and len(document["meshes"][0]["primitives"]) == 1
    assert document["accessors"][-1]["count"] == 3 * len(_CAR)
    # Kept again in another project, the merge is the one file already kept.
    _kept(store, solids, tmp_path, B, name="again")
    again = asyncio.run(store.get_node(built.root)).blobs
    assert [blob.sha256 for blob in again] == [hashlib.sha256(root.content).hexdigest()]


def test_a_mesh_key_from_a_version_the_reader_cannot_see_is_not_served(store, solids, tmp_path):
    version = _kept(store, solids, tmp_path, A)
    (body, _wheel), built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        theirs = [
            client.get(path, headers={"x-who": B})
            for path in (f"/meshes/{body}/lod0.glb", f"/meshes/{built.root}/lod2.glb")
        ]
        scene = client.get(f"/versions/{version.id}/scene", headers={"x-who": B})
        unknown = client.get(f"/meshes/{'0' * 64}/lod0.glb", headers={"x-who": B})
        mine = client.get(f"/meshes/{body}/lod0.glb", headers={"x-who": A})

    assert [r.status_code for r in theirs] == [404, 404]
    # Answered as a key nothing is stored under, so it says nothing of the key.
    assert [r.json() for r in theirs] == [unknown.json()] * 2
    assert scene.status_code == 404
    assert mine.status_code == 200


def test_a_key_or_lod_of_another_shape_is_refused_before_anything_is_read(store, solids, tmp_path):
    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)
    asked = []
    original = store.readable_mesh

    async def readable_mesh(key, file, **kw):
        asked.append((key, file))
        return await original(key, file, **kw)

    store.readable_mesh = readable_mesh
    with TestClient(create_app(store=store)) as client:
        refused = [
            client.get(f"/meshes/{key}/{lod}.glb")
            for key, lod in (
                (body.upper(), "lod0"),
                (body + "0", "lod0"),
                (body, "lod3"),
                (body, "solid"),
                (body, "model"),
            )
        ]
    assert [r.status_code for r in refused] == [404] * 5
    assert asked == []


def test_a_stored_mesh_is_read_only_as_the_mesh_its_row_names(solids, store, tmp_path):
    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)
    entry = solids.entry(body)
    solid = (entry / "solid.brep").read_bytes()

    with pytest.raises(SolidRefused):
        solids.read_mesh(body, "solid.brep", hashlib.sha256(solid).hexdigest())
    lod0 = (entry / "model.glb").read_bytes()
    assert solids.read_mesh(body, "model.glb", hashlib.sha256(lod0).hexdigest()) == lod0
    assert solids.read_mesh(body, "model.glb", hashlib.sha256(b"other").hexdigest()) is None


def test_a_merge_places_and_turns_a_kernel_mesh_as_the_kernel_does(tmp_path):
    """The frames: a pose in the build's units with Z up, carried into the meshes' glTF frame."""
    pytest.importorskip("build123d")
    from build123d import Box, Location

    from cadless import exporters

    part = Box(10, 20, 40)
    exporters.export_glb(part, str(tmp_path), "model")
    # Thirty degrees, not ninety: a box's faces turned a quarter face the same
    # ways as before, so its normals would not show whether they were turned.
    location = Location((100, 0, 5), (0, 0, 30))
    exporters.export_glb(location * part, str(tmp_path), "moved")
    turn = location.wrapped.Transformation().GetRotation()
    pose = [100, 0, 5, turn.X(), turn.Y(), turn.Z(), turn.W()]

    merged = scene_mesh.merge(
        [("box", scene_mesh.pose_matrix(pose))],
        {"box": (tmp_path / "model.glb").read_bytes()},
        most_bytes=1 << 20,
    )

    moved = (tmp_path / "moved.glb").read_bytes()
    assert _flat(scene_mesh.bounds(merged)) == pytest.approx(
        _flat(scene_mesh.bounds(moved)), abs=1e-4
    )
    assert _normals(merged) == _normals(moved)


def _normals(data: bytes) -> set[tuple[float, ...]]:
    return {
        tuple(round(float(v), 4) + 0.0 for v in normal)
        for triangles in scene_mesh._triangles(data)
        for normal in triangles.normals
    }


def test_an_unheld_assembly_is_collected_whatever_its_merged_mesh_takes(store, solids, tmp_path):
    from cadless.solid_store import collect

    version = _kept(store, solids, tmp_path, A)
    (body, wheel), built = _keys(solids)
    assemblies = [node.key for node in built.nodes]
    assert all(solids.entry(key) is not None for key in assemblies)

    async def go():
        for key in [body, wheel, *assemblies]:
            await store.release_node(key, f"version:{version.id}")
        # Room for every unheld solid: only a node with nothing worth keeping goes.
        return await collect(store, solids, grace=0, keep_bytes=1 << 30, now=lambda: 4e9)

    retired = asyncio.run(go())

    assert sorted(retired) == sorted(assemblies)
    assert all(solids.entry(key) is None for key in assemblies)
    assert solids.entry(body) is not None and solids.entry(wheel) is not None


def test_a_merge_too_large_is_marked_and_not_tried_again(store, solids, tmp_path, monkeypatch):
    from cadless import solid_store
    from cadless.solid_store import MERGED_REFUSED_LOD

    tried = []
    original = scene_mesh.merge

    def merge(*args, **kwargs):
        tried.append(kwargs["most_bytes"])
        return original(*args, **kwargs)

    monkeypatch.setattr(solid_store, "MERGED_MOST_BYTES", 100)
    monkeypatch.setattr(scene_mesh, "merge", merge)
    _kept(store, solids, tmp_path, A, name="first")
    first = len(tried)
    _kept(store, solids, tmp_path, B, name="again")
    _parts, built = _keys(solids)

    node = asyncio.run(store.get_node(built.root))
    assert [blob.lod for blob in node.blobs] == [MERGED_REFUSED_LOD]
    assert solids.entry(built.root) is None
    assert first == len(built.nodes) and len(tried) == first


def test_a_merge_is_sized_from_its_meshes_counts_before_any_is_decoded():
    document, binary = _triangle_document(2.0)
    # A file claiming far more than it holds: decoded first, it would be refused
    # for reaching past its buffer, after the arrays were made.
    document["accessors"][0]["count"] = 10**9
    claimed = _glb(document, binary)

    with pytest.raises(scene_mesh.MergeTooLarge):
        scene_mesh.merge(
            [("a", scene_mesh.pose_matrix([0, 0, 0, 0, 0, 0, 1]))],
            {"a": claimed},
            most_bytes=1 << 20,
        )


def _malformed(change) -> bytes:
    document, binary = _triangle_document(2.0)
    change(document)
    return _glb(document, binary)


_MALFORMED = {
    "a number past a double": lambda d: d["nodes"][1].update(translation=[10**400, 0, 0]),
    "a matrix past a double": lambda d: d["nodes"][1].update(matrix=[10**400] * 16),
    "children not a list": lambda d: d["nodes"][0].update(children=5),
    "scene nodes not a list": lambda d: d["scenes"][0].update(nodes=5),
    "primitives not a list": lambda d: d["meshes"][0].update(primitives=5),
}


@pytest.mark.parametrize("change", list(_MALFORMED.values()), ids=list(_MALFORMED))
def test_a_malformed_mesh_is_refused_as_one(change):
    data = _malformed(change)
    with pytest.raises(ValueError):
        scene_mesh.bounds(data)
    with pytest.raises(ValueError):
        scene_mesh.merge(
            [("a", scene_mesh.pose_matrix([0, 0, 0, 0, 0, 0, 1]))], {"a": data}, most_bytes=1 << 20
        )


def test_bounds_past_a_double_are_refused_as_no_bounds():
    data = _malformed(lambda d: d["accessors"][0].update(min=[-(10**400), 0, 0]))
    with pytest.raises(ValueError):
        scene_mesh.bounds(data)


def test_a_mesh_nested_past_what_json_reads_is_refused_as_one():
    document, binary = _triangle_document(2.0)
    text = json.dumps(document).encode()
    deep = text[:-1] + b', "extras": ' + b"[" * 100_000 + b"]" * 100_000 + b"}"
    with pytest.raises(ValueError):
        scene_mesh.bounds(_glb(deep, binary))


def test_a_merge_placing_a_mesh_past_what_a_float_holds_is_refused():
    with pytest.raises(ValueError, match="not a finite number"):
        scene_mesh.merge(
            [("a", scene_mesh.pose_matrix([1e140, 0, 0, 0, 0, 0, 1]))],
            {"a": _triangle_glb(2.0)},
            most_bytes=1 << 20,
        )


def test_a_scene_places_each_node_relative_to_its_parent_with_its_own_use():
    from cadless.scene import scene_document
    from cadless.store import StoredNode

    def node(key, kind, members=()):
        doc = {"kind": kind, "members": list(members)}
        return StoredNode(
            key=key, kind=kind, doc=doc, recipe=None, params={}, created_at="", blobs=()
        )

    group_pose = [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    leaf_pose = [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    nodes = {
        "root": node("root", "members", [{"name": "g", "key": "group", "pose": group_pose}]),
        "group": node(
            "group",
            "members",
            [{"name": "p", "key": "leaf", "pose": leaf_pose, "use": "opened"}],
        ),
        "leaf": node("leaf", "solid"),
    }

    scene = scene_document("root", nodes, name="r", scale=1.0, leaf_box=lambda _n: None, most=10)

    [_root, group, leaf] = scene["nodes"]
    assert group["m"][12:15] == [10.0, 0.0, 0.0]
    assert leaf["m"][12:15] == [0.0, 3.0, 0.0]
    assert (group["use"], leaf["use"]) == ("unit", "opened")


@pytest.mark.parametrize("limit", ["MOST_ITEMS", "MOST_PLACEMENTS"])
def test_a_tree_past_what_one_scene_describes_is_refused_as_such(
    store, solids, tmp_path, monkeypatch, limit
):
    from backend.routers import scene as scene_routes

    version = _kept(store, solids, tmp_path, A)
    monkeypatch.setattr(scene_routes, limit, 2)

    with TestClient(create_app(store=store)) as client:
        answered = client.get(f"/versions/{version.id}/scene")

    assert answered.status_code == 409


def test_a_version_of_one_solid_is_a_scene_of_its_root_alone(store, solids, tmp_path):
    async def go():
        project = await store.create_project("bar", owner=A)
        version = await store.add_version(project.id, "a bar", CODE, True, owner=A)
        source = tmp_path / "one"
        source.mkdir()
        (source / "solid.brep").write_bytes(b"body")
        key = await store.keep_version_solid(
            version.id,
            solids,
            source,
            recipe=CODE,
            params=PARAMS,
            types=TYPES,
            built_on=BUILT_ON,
            owner=A,
        )
        return version, key

    version, key = asyncio.run(go())
    with TestClient(create_app(store=store)) as client:
        scene = client.get(f"/versions/{version.id}/scene").json()

    assert scene["nodes"] == [{"item": key, "name": "bar"}]
    assert scene["items"][key]["kind"] == "leaf"


def test_a_cached_mesh_is_confirmed_only_to_a_reader_of_it(store, solids, tmp_path):
    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)
    path = f"/meshes/{body}/lod2.glb"

    with TestClient(create_app(store=store)) as client:
        first = client.get(path)
        tag = {"if-none-match": first.headers["etag"]}
        mine = client.get(path, headers=tag)
        theirs = client.get(path, headers={**tag, "x-who": B})

    assert first.headers["cache-control"] == "private, no-cache"
    assert "Cookie" in first.headers["vary"] and "Authorization" in first.headers["vary"]
    assert (mine.status_code, mine.content) == (304, b"")
    assert theirs.status_code == 404


def test_a_mesh_of_more_nodes_than_one_shape_holds_is_refused_before_they_are_walked():
    document, binary = _triangle_document(2.0)
    # Nodes that draw nothing, hung under the root: each costs a walk all the same.
    extra = list(range(len(document["nodes"]), len(document["nodes"]) + scene_mesh.MOST_NODES))
    document["nodes"][0]["children"] += extra
    document["nodes"] += [{} for _ in extra]

    with pytest.raises(ValueError, match="holds more than"):
        scene_mesh.bounds(_glb(document, binary))


def test_leaves_too_large_together_to_merge_are_refused_before_any_is_read(
    store, solids, tmp_path, monkeypatch
):
    from cadless import solid_store
    from cadless.solid_store import MERGED_REFUSED_LOD

    read = []
    original = solids.read_mesh

    def read_mesh(key, *args, **kwargs):
        read.append(key)
        return original(key, *args, **kwargs)

    # Room for either leaf's coarse mesh alone, not for both.
    monkeypatch.setattr(solid_store, "_MERGE_READ_MOST", len(_triangle_glb(2.0)) + 1)
    monkeypatch.setattr(solids, "read_mesh", read_mesh)
    _kept(store, solids, tmp_path, A)
    _parts, built = _keys(solids)

    node = asyncio.run(store.get_node(built.root))
    assert [blob.lod for blob in node.blobs] == [MERGED_REFUSED_LOD]
    assert len(set(read)) <= 1  # the axle's one leaf, never both for the root


def test_a_holder_spelled_otherwise_than_its_version_reaches_no_mesh(store, solids, tmp_path):
    version = _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)

    async def go():
        await store.release_node(body, f"version:{version.id}")
        await store.hold_node(body, f"version:0{version.id}")

    asyncio.run(go())
    with TestClient(create_app(store=store)) as client:
        answered = client.get(f"/meshes/{body}/lod0.glb")

    assert answered.status_code == 404


def test_a_mesh_rewritten_while_it_is_served_is_cut_short(store, solids, tmp_path, monkeypatch):
    from backend.routers.scene import MeshChanged

    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)
    original = solids.open_mesh

    def open_mesh(key, file, sha256, cap=None):
        reader = original(key, file, sha256, cap)
        # Rewritten in place, the same length, once its bytes were found sound.
        path = solids.entry(key) / file
        path.write_bytes(_triangle_glb(9.0))
        return reader

    monkeypatch.setattr(solids, "open_mesh", open_mesh)
    path = f"/meshes/{body}/lod0.glb"
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver")],
        "client": ("testclient", 1),
        "server": ("testserver", 80),
    }
    sent, asked = [], []

    async def receive():
        asked.append(1)
        if len(asked) == 1:
            return {"type": "http.request", "body": b"", "more_body": False}
        await anyio.sleep_forever()  # the client stays: nothing disconnects

    async def send(message):
        sent.append(message)

    app = create_app(store=store)
    with TestClient(app) as client, pytest.raises(MeshChanged):
        client.portal.call(app, scope, receive, send)

    [start] = [m for m in sent if m["type"] == "http.response.start"]
    length = int(dict(start["headers"])[b"content-length"])
    body_bytes = sum(len(m.get("body", b"")) for m in sent if m["type"] == "http.response.body")
    # The client is told the whole length and sent less: it sees a response cut short.
    assert start["status"] == 200 and body_bytes < length


def test_a_mesh_whose_json_is_past_the_bound_gives_no_head(store, solids, tmp_path):
    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)

    assert solids.mesh_head(body, "lod2.glb", 10_000) is not None
    assert solids.mesh_head(body, "lod2.glb", 10) is None


def test_a_merged_mesh_is_recorded_only_on_a_members_node(store, solids, tmp_path):
    from cadless.store import MERGED_LOD, Blob

    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)

    recorded = asyncio.run(store.record_merged(body, Blob("glb", "x", 1, "0" * 64, MERGED_LOD)))

    assert recorded is False
    assert MERGED_LOD not in [blob.lod for blob in asyncio.run(store.get_node(body)).blobs]


def test_a_mesh_drawn_with_more_primitives_than_one_shape_holds_is_refused():
    document, binary = _triangle_document(2.0)
    # Few enough nodes and draws each; their primitives over every draw are not.
    draws = scene_mesh.MOST_PRIMITIVE_USES // 200 + 1
    primitive = document["meshes"][0]["primitives"][0]
    document["meshes"][0]["primitives"] = [primitive] * 200
    document["nodes"][0]["children"] = list(range(1, draws + 1))
    document["nodes"][1:] = [{"mesh": 0} for _ in range(draws)]

    with pytest.raises(ValueError, match="primitives"):
        scene_mesh.bounds(_glb(document, binary))


@pytest.mark.parametrize("where", ["scene", "children"])
def test_a_node_list_longer_than_a_file_s_nodes_is_refused_before_it_is_walked(where):
    document, binary = _triangle_document(2.0)
    repeated = scene_mesh.MOST_NODES + 1
    if where == "scene":
        document["scenes"][0]["nodes"] = [0] * repeated
    else:
        document["nodes"][0]["children"] = [1] * repeated

    with pytest.raises(ValueError, match="node lists name more than"):
        scene_mesh.bounds(_glb(document, binary))


def test_node_lists_naming_more_than_a_file_s_nodes_altogether_are_refused():
    document, binary = _triangle_document(2.0)
    # Each list well within a file's nodes; together, far past them. Walked
    # depth first, every list would be queued before any repeat was met.
    chain = 4
    document["nodes"] = [{"children": [at + 1] * 2000} for at in range(chain)] + [{"mesh": 0}]

    with pytest.raises(ValueError, match="node lists name more than"):
        scene_mesh.bounds(_glb(document, binary))


#: The most faces, and so primitives, a part measured for the reader's caps
#: draws, and the JSON its coarse mesh spends on them: a 550-cell honeycomb wall.
_LARGEST_FACES, _LARGEST_JSON = 3262, 1_379_268


def test_the_largest_part_measured_is_drawn_whole():
    document, binary = _triangle_document(2.0)
    primitive = document["meshes"][0]["primitives"][0]
    document["meshes"][0]["primitives"] = [primitive] * _LARGEST_FACES  # drawn once

    box = scene_mesh.bounds(_glb(document, binary))

    assert _flat(box) == pytest.approx([0.0, 0.0, 0.0, 2.0, 0.0, 2.0], abs=1e-6)


def test_a_leaf_whose_coarse_mesh_holds_as_much_json_as_the_largest_part_has_its_box(
    store, solids, tmp_path, monkeypatch
):
    def padded(size: float) -> bytes:
        document, binary = _triangle_document(size)
        # Every level padded to one length: a coarser level is never stored larger.
        document["extras"] = {"pad": "x" * (_LARGEST_JSON - len(json.dumps(document)))}
        return _glb(document, binary)

    # This very module, as pytest imported it: the stand-in measure reads it.
    monkeypatch.setattr(sys.modules[__name__], "_triangle_glb", padded)
    version = _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)
    assert (solids.entry(body) / "lod2.glb").stat().st_size >= _LARGEST_JSON

    with TestClient(create_app(store=store)) as client:
        scene = client.get(f"/versions/{version.id}/scene").json()

    assert scene["items"][body]["bbox"] == [[0.0, 0.0, 0.0], [10.0, 0.0, 10.0]]


def _identity_merge(data: bytes) -> bytes:
    return scene_mesh.merge(
        [("a", scene_mesh.pose_matrix([0, 0, 0, 0, 0, 0, 1]))], {"a": data}, most_bytes=1 << 20
    )


def test_a_mesh_whose_indices_reach_past_its_positions_is_not_merged():
    document, binary = _triangle_document(2.0)
    data = _glb(document, binary[:-12] + struct.pack("<3I", 0, 1, 7))

    with pytest.raises(ValueError, match="reach past its positions"):
        _identity_merge(data)


def test_an_accessor_reading_past_its_view_is_refused_though_the_buffer_holds_it():
    # The positions take 36 bytes; the view gives them 24 of a 48-byte buffer.
    data = _malformed(lambda d: d["bufferViews"][0].update(byteLength=24))

    with pytest.raises(ValueError, match="reaches past its buffer"):
        _identity_merge(data)


def test_a_view_whose_stride_is_shorter_than_an_item_is_refused():
    data = _malformed(lambda d: d["bufferViews"][0].update(byteStride=4))

    with pytest.raises(ValueError, match="stride is shorter"):
        _identity_merge(data)


def test_a_node_met_twice_is_refused():
    data = _malformed(lambda d: d["nodes"][0].update(children=[1, 1]))

    with pytest.raises(ValueError, match="not a tree"):
        scene_mesh.bounds(data)


def test_a_float_past_what_this_reads_is_refused():
    data = _malformed(lambda d: d["nodes"][1].update(translation=[1e200, 0.0, 0.0]))

    with pytest.raises(ValueError, match="placement is not numbers"):
        scene_mesh.bounds(data)


def _overflowing(size: float) -> bytes:
    """A triangle whose nodes' scales, each within what is read, multiply past a double."""
    document, binary = _triangle_document(size)
    document["nodes"][0]["scale"] = [1e149] * 3
    document["nodes"][1]["scale"] = [1e149] * 3
    document["accessors"][0]["max"] = [1e149] * 3
    # Every level one length: a coarser level is never stored larger.
    document["extras"] = {"pad": "x" * (1000 - len(json.dumps(document)))}
    return _glb(document, binary)


def test_bounds_multiplied_past_a_double_are_refused():
    with pytest.raises(ValueError, match="not finite"):
        scene_mesh.bounds(_overflowing(2.0))


def test_a_leaf_whose_box_overflows_has_none_and_leaves_its_assembly_s_box_whole(
    store, solids, tmp_path, monkeypatch
):
    plain = _triangle_glb
    # Every level of the body's, the wheel's as they were.
    monkeypatch.setattr(
        sys.modules[__name__],
        "_triangle_glb",
        lambda size: _overflowing(size) if size >= _SIZES[b"body"] else plain(size),
    )
    version = _kept(store, solids, tmp_path, A)
    (body, wheel), built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        items = client.get(f"/versions/{version.id}/scene").json()["items"]

    assert items[body]["bbox"] is None
    assert items[wheel]["bbox"] is not None
    root = items[built.root]["bbox"]
    assert root is not None and all(v is not None for corner in root for v in corner)


def test_one_scene_reads_no_more_leaf_heads_than_its_bound(store, solids, tmp_path, monkeypatch):
    from backend.routers import scene as scene_routes

    version = _kept(store, solids, tmp_path, A)
    (body, wheel), _built = _keys(solids)
    # Room for either leaf's head, not both.
    one = max(len(solids.mesh_head(key, "lod2.glb", 1 << 20)) for key in (body, wheel))
    monkeypatch.setattr(scene_routes, "_HEADS_MOST", one)

    with TestClient(create_app(store=store)) as client:
        items = client.get(f"/versions/{version.id}/scene").json()["items"]

    assert sorted(items[key]["bbox"] is None for key in (body, wheel)) == [False, True]


def test_a_cached_copy_asked_for_by_any_tag_is_confirmed_to_a_reader_alone(store, solids, tmp_path):
    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)
    path = f"/meshes/{body}/lod2.glb"

    with TestClient(create_app(store=store)) as client:
        mine = client.get(path, headers={"if-none-match": "*"})
        theirs = client.get(path, headers={"if-none-match": "*", "x-who": B})

    assert (mine.status_code, mine.content) == (304, b"")
    assert theirs.status_code == 404


def test_a_tree_past_its_cap_is_refused_before_the_level_past_it_is_read(
    store, solids, tmp_path, monkeypatch
):
    version = _kept(store, solids, tmp_path, A)
    read = []
    original = store.nodes

    async def nodes(keys):
        read.extend(keys)
        return await original(keys)

    monkeypatch.setattr(store, "nodes", nodes)
    with pytest.raises(OverflowError):
        asyncio.run(store.version_nodes(version.id, most=1))

    assert len(read) == 1  # the root, and no member of it


def test_a_mesh_grown_past_the_cap_while_it_is_checked_is_not_served(
    store, solids, tmp_path, monkeypatch
):
    from cadless import staging

    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)
    path = solids.entry(body) / LEVELS[0]
    size = path.stat().st_size
    grown = path.read_bytes() + b"x" * 64
    original = staging.open_file

    def open_file(held, name, cap):
        reader = original(held, name, cap)
        path.write_bytes(grown)  # after the size was checked at open, before it is read
        return reader

    monkeypatch.setattr(staging, "open_file", open_file)
    # Named by the grown bytes' own digest: only the cap refuses them.
    assert solids.open_mesh(body, LEVELS[0], hashlib.sha256(grown).hexdigest(), size) is None


def test_a_tree_s_merged_meshes_stay_within_one_bound_for_the_whole_tree(
    store, solids, tmp_path, monkeypatch
):
    from cadless import solid_store
    from cadless.solid_store import MERGED_REFUSED_LOD
    from cadless.store import MERGED_LOD

    # The axle's merged mesh fits; the root's, a triangle more, would take the
    # tree past it, whichever of the two is merged first.
    bound = 760
    monkeypatch.setattr(solid_store, "MERGED_BUILD_MOST_BYTES", bound)
    _kept(store, solids, tmp_path, A)
    _parts, built = _keys(solids)
    [axle] = [node.key for node in built.nodes if node.key != built.root]

    rows = {key: asyncio.run(store.get_node(key)).blobs for key in (built.root, axle)}
    assert [blob.lod for blob in rows[built.root]] == [MERGED_REFUSED_LOD]
    assert [blob.lod for blob in rows[axle]] == [MERGED_LOD]
    assert sum(blob.bytes for blobs in rows.values() for blob in blobs) <= bound


def test_once_a_tree_s_merged_meshes_are_at_their_bound_no_leaf_is_read_for_more(
    store, solids, tmp_path, monkeypatch
):
    from cadless import solid_store
    from cadless.solid_store import MERGED_REFUSED_LOD

    read = []
    original = solids.read_mesh

    def read_mesh(key, *args, **kwargs):
        read.append(key)
        return original(key, *args, **kwargs)

    monkeypatch.setattr(solid_store, "MERGED_BUILD_MOST_BYTES", 0)
    monkeypatch.setattr(solids, "read_mesh", read_mesh)
    _kept(store, solids, tmp_path, A)
    _parts, built = _keys(solids)

    for node in built.nodes:
        assert [b.lod for b in asyncio.run(store.get_node(node.key)).blobs] == [MERGED_REFUSED_LOD]
    assert read == []


# --- a distinct part's file by its key ---------------------------------------------


def _stl_corners(data: bytes) -> list[tuple[float, ...]]:
    (count,) = struct.unpack_from("<I", data, 80)
    return [
        tuple(round(v, 4) for v in struct.unpack_from("<9f", data, 84 + 50 * n + 12))
        for n in range(count)
    ]


def test_an_item_s_stl_by_key_is_the_same_bytes_from_every_version_holding_it(
    store, solids, tmp_path
):
    _kept(store, solids, tmp_path, A, name="mine")
    _kept(store, solids, tmp_path, B, name="theirs")
    (_body, wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        fetched = [client.get(f"/items/{wheel}/file/stl", headers={"x-who": who}) for who in (A, B)]

    assert [r.status_code for r in fetched] == [200, 200]
    assert fetched[0].headers["content-type"] == "model/stl"
    assert fetched[0].content == fetched[1].content
    # The wheel's own triangle, at its own origin, wherever the car places it.
    size = _SIZES[b"wheel"] + _FINER[0]
    assert len(_stl_corners(fetched[0].content)) == 1
    assert max(abs(v) for v in _stl_corners(fetched[0].content)[0]) == pytest.approx(size, abs=1e-3)


def test_an_item_s_3mf_by_key_holds_its_one_solid(store, solids, tmp_path):
    import io
    import zipfile

    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        got = client.get(f"/items/{body}/file/3mf")

    assert got.status_code == 200 and got.headers["content-type"] == "model/3mf"
    model = zipfile.ZipFile(io.BytesIO(got.content)).read("3D/3dmodel.model").decode()
    assert model.count("<object ") == 1


def test_an_item_file_key_the_reader_cannot_see_is_not_served(store, solids, tmp_path):
    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        theirs = client.get(f"/items/{body}/file/stl", headers={"x-who": B})
        unknown = client.get(f"/items/{'0' * 64}/file/stl", headers={"x-who": B})
        mine = client.get(f"/items/{body}/file/stl", headers={"x-who": A})

    assert (theirs.status_code, unknown.status_code, mine.status_code) == (404, 404, 200)
    assert theirs.json() == unknown.json()


@pytest.mark.parametrize("path", ["file/obj", "file/glb", "file/step"])
def test_an_item_file_of_a_kind_its_entry_does_not_serve_is_not_found(
    store, solids, tmp_path, path
):
    # By key, a part is offered as the meshes its entry holds: its STEP is the
    # version's, offered by its number there.
    _kept(store, solids, tmp_path, A)
    (body, _wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        assert client.get(f"/items/{body}/{path}").status_code == 404


def test_an_item_file_held_only_by_an_unverified_copy_is_not_served_by_key(store, solids, tmp_path):
    _kept(store, solids, tmp_path, A, unverified_copy=True)
    (_body, wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        copied = client.get(f"/items/{wheel}/file/stl", headers={"x-who": A})
        unknown = client.get(f"/items/{'0' * 64}/file/stl", headers={"x-who": A})

    assert copied.status_code == 404 and copied.json() == unknown.json()


def test_an_item_file_held_by_a_version_of_its_own_beside_a_copy_is_served_by_key(
    store, solids, tmp_path
):
    _kept(store, solids, tmp_path / "copy", A, name="copied", unverified_copy=True)
    _kept(store, solids, tmp_path, A, name="mine")
    (_body, wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        assert client.get(f"/items/{wheel}/file/stl", headers={"x-who": A}).status_code == 200


async def _mark_catalog(store, version, item_id: str) -> None:
    await store.set_catalog_item_id(version.project_id, item_id)


def test_an_item_file_held_only_by_a_catalog_preview_is_not_served_by_key(
    store, solids, tmp_path, monkeypatch
):
    from backend import catalog_state

    version = _kept(store, solids, tmp_path, A)
    asyncio.run(_mark_catalog(store, version, "old-kit"))
    monkeypatch.setattr(catalog_state, "preview_items", lambda ids, **_: set(ids))
    (_body, wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        assert client.get(f"/items/{wheel}/file/stl", headers={"x-who": A}).status_code == 404


def test_an_item_file_held_by_the_callers_own_catalogue_item_is_vouched_for_by_their_catalogue(
    store, solids, tmp_path, monkeypatch
):
    from backend import catalog_state

    version = _kept(store, solids, tmp_path, A)
    asyncio.run(store.set_catalog_item_id(version.project_id, "kit", owner=A))
    # Only A's own received catalogue holds a rebuilt copy of the item.
    monkeypatch.setattr(
        catalog_state, "preview_items", lambda ids, *, holder: set() if holder == A else set(ids)
    )
    (_body, wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        assert client.get(f"/items/{wheel}/file/stl", headers={"x-who": A}).status_code == 200


def test_an_item_file_held_by_a_shared_preview_is_judged_by_the_shared_catalogue(
    store, solids, tmp_path, monkeypatch
):
    """The caller's own catalogue holding a rebuilt item of the same id vouches
    for their copy's files, not for the shared item's."""
    from backend import catalog_state

    version = _kept(store, solids, tmp_path, A)
    asyncio.run(_mark_catalog(store, version, "kit"))
    monkeypatch.setattr(
        catalog_state, "preview_items", lambda ids, *, holder: set() if holder == B else set(ids)
    )
    (_body, wheel), _built = _keys(solids)

    with TestClient(create_app(store=store)) as client:
        assert client.get(f"/items/{wheel}/file/stl", headers={"x-who": B}).status_code == 404


def test_an_item_file_past_the_bytes_one_is_written_from_is_refused_unread(
    store, solids, tmp_path, monkeypatch
):
    from cadless.config import settings

    _kept(store, solids, tmp_path, A)
    (_body, wheel), _built = _keys(solids)
    monkeypatch.setattr(settings, "worker_file_max_bytes", 1)
    monkeypatch.setattr(solids, "read_mesh", lambda *a: pytest.fail("read"))

    with TestClient(create_app(store=store)) as client:
        refused = client.get(f"/items/{wheel}/file/stl", headers={"x-who": A})

    assert refused.status_code == 409 and "past" in refused.json()["detail"]
