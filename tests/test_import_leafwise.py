"""A kit rebuilt leaf by leaf leaves what a run of its script leaves.

An import does not run a kit's script: it builds the kit's leaves, each in a
process of its own (:mod:`cadless.catalog.leafwise`). What vouches that the two
are one build is here: for each shape of kit, the script is run once and the
leaves are built, and the two are held to the same solids, each part in the
same place, and the same measurements.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cadless import exporters, mesh_files, pipeline, reaper, scene_mesh, solid_store, worker
from cadless.artifact_kinds import ASSEMBLY_FILES, leaf_file
from cadless.catalog import importer, leafwise
from cadless.catalog.flatten import flatten
from cadless.catalog.item import item_from_document
from cadless.catalog.leafwise import (
    WHOLE_MOST_PARTS,
    Progress,
    plan_of,
    rebuild_kit,
)
from cadless.catalog.opaque import opaque_item
from cadless.catalog.rebuild import (
    IMPORT_BUDGET_SECS,
    MOST_KIT_KEPT_BYTES,
    MOST_PARTS,
    MOST_PLACED_PARTS,
    RebuildRefused,
    RebuildUnavailable,
)
from cadless.closure import ResolvedLeaf
from cadless.config import Settings
from cadless.server_paths import TOLD_MOST
from cadless.solid_store import SolidStore
from cadless.store import Store
from tests.item_fixtures import assembly, leaf, member
from tests.kit_fixtures import kit_documents
from tests.live_server import LiveServer
from tests.measuring import measures
from tests.test_worker_items import _read_back
from worker import service

BOX = "from build123d import Box\n\nparams = {'w': 10.0}\n\nresult = Box(params['w'], 6, 4)\n"
# Placed by its own recipe: the solid a script run keeps is then not where the leaf stands.
MOVED = (
    "from build123d import Box, Pos, Rot\n\nparams = {'w': 3.0}\n\n"
    "result = Pos(1, 2, 3) * Rot(0, 0, 30) * Box(params['w'], 2, 2)\n"
)
ROUND = (
    "from build123d import Cylinder\n\nparams = {'r': 2.0}\n\nresult = Cylinder(params['r'], 9)\n"
)
TWO = (
    "from build123d import Box, Compound, Pos\n\nparams = {'w': 2.0}\n\n"
    "result = Compound(children=[Box(params['w'], 1, 1), Pos(9, 0, 0) * Box(1, 1, 1)])\n"
)
QUARTER = [0, 0, 0.707107, 0.707107]
# A turn onto no axis: a sixth of a turn about an axis that is none of them.
ODD = [0.288675, 0.288675, 0.288675, 0.866025]


def _floats(**values: float) -> dict:
    return {name: {"type": "float", "value": value} for name, value in values.items()}


def _items(*documents: dict) -> dict:
    return {document["key"]: item_from_document(document) for document in documents}


def nested_kit() -> tuple[dict, str]:
    """A solid placed many times, some turned off the axes; two levels of members; a
    pattern; a member placed with params of its own; a recipe that places its result."""
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))
    moved = leaf("moved", recipe=MOVED, params=_floats(w=3.0))
    pin = leaf("pin", recipe=ROUND, params=_floats(r=2.0))
    inner = assembly(
        "inner",
        [
            member("pin", pin, at=[0, 0, 20, 0, 0, 0, 1]),
            member("tab", moved, at=[4, 0, 0, *QUARTER]),
            member("wide", box, at=[0, 30, 0, 0, 0, 0, 1], params={"w": 14.0}),
        ],
    )
    middle = assembly(
        "middle",
        [
            member("in", inner, at=[0, 0, 50, *ODD]),
            member("row", pin, pattern=[[x, 0, 0, 0, 0, 0, 1] for x in (60, 70, 80)]),
        ],
    )
    root = assembly(
        "kit",
        [
            member("base", box),
            member("lid", box, at=[0, 0, 30, *QUARTER]),
            member("lean", box, at=[0, -40, 0, *ODD]),
            member("sub", middle, at=[100, 0, 0, 0, 0, 0, 1]),
            member("sub2", middle, at=[-100, 5, 0, *QUARTER]),
            # The kit's far corner is a round solid turned off the axes: the box
            # it stands in is smaller than its own box turned.
            member("far", pin, at=[300, 200, 0, *ODD]),
        ],
    )
    return _items(box, moved, pin, inner, middle, root), root["key"]


def helpers_kit() -> tuple[dict, str]:
    """The suite's kit of recipes that share helpers, in sub-assemblies in a row."""
    documents = kit_documents(4, group=2)
    return _items(*documents), documents[0]["key"]


def opaque_kit(tmp_path: Path) -> tuple[dict, str]:
    """A root placing a schema-1 item, read as the one solid its last script builds."""
    directory = tmp_path / "plate"
    directory.mkdir()
    (directory / "step1.py").write_text(BOX)
    (directory / "step2.py").write_text(MOVED)
    steps = [
        {"index": 1, "instruction": "Start", "code": "step1.py"},
        {
            "index": 2,
            "instruction": "End",
            "code": "step2.py",
            "geometry": {"volume": 12.0, "bbox": [3.0, 2.0, 2.0]},
        },
    ]
    manifest = {"id": "plate", "name": "Plate", "domain": "mechanical", "steps": steps}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    opaque = opaque_item(directory)
    document = opaque.model_dump(mode="json")
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))
    root = assembly("holder", [member("old", document, at=[0, 0, 9, *ODD]), member("box", box)])
    return {opaque.key: opaque, **_items(box, root)}, root["key"]


@pytest.fixture
def built(tmp_path, monkeypatch):
    """The worker service on loopback in this process, and what builds a kit both ways
    against it: ``(run of its script, its leaves built)`` of ``(items, root)``."""
    monkeypatch.setattr(reaper, "take_charge", lambda: None)
    monkeypatch.setattr(reaper, "running", frozenset)
    monkeypatch.setattr(reaper, "stop_all_since", lambda before: None)
    monkeypatch.setattr(service, "_stopped", None)
    data = tmp_path / "data"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(data / "worker-staging"))
    monkeypatch.setenv("CADLESS_EXEC_TIMEOUT_SECS", "120")
    live = LiveServer(service.app).start()
    cfg = Settings(
        worker_url=f"http://127.0.0.1:{live.port}",
        data_dir=data,
        worker_staging_dir=data / "worker-staging",
        exec_timeout_secs=120,
    )
    store = Store(db_path=data / "db.sqlite", artifacts_dir=data / "artifacts")
    asyncio.run(store.init())
    solids = SolidStore.for_settings(cfg)
    made = iter(range(100))

    def both(items, root, progress=None, scale=1.0, **given):
        out = tmp_path / f"script-{next(made)}"
        out.mkdir()
        # As an import's one step runs it: built, measured and its motion written.
        script = pipeline.rebuild(
            flatten(items, root).code,
            export_dir=str(out),
            describe=False,
            config=Settings(worker_url="", exec_timeout_secs=120),
            export_scale=scale,
        ).result
        kit = tmp_path / f"kit-{next(made)}"
        kit.mkdir()
        plan = plan_of(items, root, solids, scale)
        mine = cfg.model_copy(update=given)
        leaves = asyncio.run(
            rebuild_kit(plan, kit, store=store, solids=solids, settings=mine, progress=progress)
        )
        return (script, out), (leaves, kit)

    both.solids, both.store, both.cfg = solids, store, cfg
    try:
        yield both
    finally:
        live.stop()


def _where_parts_stand(directory: Path, parts: list[dict]) -> list[tuple]:
    """The corners of the box each part's own mesh stands in where the part places it:
    read from the solid's GLB, every point moved by the part's location."""
    files = exporters.solid_files(directory, "solid_glb")
    meshes = {}
    stood = []
    for part in parts:
        solid = part["solid"]
        if solid not in meshes:
            data = mesh_files.glb_bytes(files[solid], 1 << 26)
            meshes[solid] = mesh_files.glb_mesh(data, most_triangles=1 << 20)[0]
        placed = mesh_files.placed(meshes[solid], part["location"])
        stood.append((placed.min(axis=0), placed.max(axis=0)))
    return stood


def _held_to_the_script(script, leaves, scale: float = 1.0) -> None:
    """``scale`` is the millimetres one of the kit's units is: what is read in
    millimetres is held as closely, in the kit's units, as at no scale."""
    (ran, script_dir), (kit, kit_dir) = script, leaves
    assert ran.ok, ran.error
    # The same solids under the same numbers, each part naming the same one.
    assert [part["name"] for part in kit.parts] == [part["name"] for part in ran.parts]
    assert [part["solid"] for part in kit.parts] == [part["solid"] for part in ran.parts]
    for kind in ("solid_glb", "solid_step"):
        assert len(exporters.solid_files(kit_dir, kind)) == len(
            exporters.solid_files(script_dir, kind)
        )
    # Each part stands where the script stood it.
    for ours, theirs in zip(
        _where_parts_stand(kit_dir, kit.parts),
        _where_parts_stand(script_dir, ran.parts),
        strict=True,
    ):
        np.testing.assert_allclose(ours[0], theirs[0], atol=1e-4 * scale)
        np.testing.assert_allclose(ours[1], theirs[1], atol=1e-4 * scale)
    assert kit.volume == pytest.approx(ran.volume, rel=1e-9)
    assert kit.bbox == pytest.approx(ran.bbox, abs=1e-6)
    # The whole, put together from the solids' meshes, draws what the kernel's
    # whole draws: the same box, a node for each part under its name, in order.
    ours, theirs = ((d / "assembly.glb").read_bytes() for d in (kit_dir, script_dir))
    for mine, its in zip(_points_drawn(ours), _points_drawn(theirs), strict=True):
        np.testing.assert_allclose(mine, its, atol=1e-4 * scale)
    assert _names_drawn(ours) == _names_drawn(theirs)


def _points_drawn(data: bytes) -> tuple:
    """The corners of the box every point a whole GLB draws stands in."""
    points = mesh_files.glb_mesh(data, most_triangles=1 << 20)[0]
    return points.min(axis=0), points.max(axis=0)


def _names_drawn(data: bytes) -> list[str]:
    """The names of a whole GLB's nodes that draw a mesh, or hold those that do, in
    the order a walk from its root meets them."""
    size = scene_mesh.json_length(data[: scene_mesh.HEAD_BYTES])
    nodes = json.loads(data[scene_mesh.HEAD_BYTES : scene_mesh.HEAD_BYTES + size])["nodes"]
    found, ahead = [], [0]
    while ahead:
        node = nodes[ahead.pop()]
        if "name" in node:
            found.append(node["name"])
        ahead.extend(reversed(node.get("children", [])))
    return found


@measures
def test_a_nested_kit_built_leaf_by_leaf_is_its_script_s_build(built):
    items, root = nested_kit()
    progress = Progress()

    script, (kit, kit_dir) = built(items, root, progress=progress)

    _held_to_the_script(script, (kit, kit_dir))
    # Four leaves: the box, the same box wider, the pin, the tab.
    assert kit.said["leaves"] == kit.said["leaves_built"] == 4
    assert (progress.total, progress.done, progress.built) == (4, 4, 4)
    # The whole, small enough for one process: its STEP and its measured motion,
    # as the script's run leaves them.
    assert kit.said["assembly_step"] is True
    assert (kit_dir / "assembly.step").is_file()
    ours, theirs = (json.loads((d / "assembly.json").read_text()) for d in (kit_dir, script[1]))
    assert ours["order"] == theirs["order"]


@measures
def test_a_kit_of_recipes_sharing_helpers_built_leaf_by_leaf_is_its_script_s_build(built):
    script, leaves = built(*helpers_kit())

    _held_to_the_script(script, leaves)


@measures
def test_a_kit_placing_a_schema_1_item_built_leaf_by_leaf_is_its_script_s_build(built, tmp_path):
    script, leaves = built(*opaque_kit(tmp_path))

    _held_to_the_script(script, leaves)


@measures
def test_a_kit_past_what_one_process_measures_has_its_whole_step_written_of_its_stored_solids(
    built, monkeypatch
):
    # The same kit, held to be too many parts for one process to measure: the
    # whole's box from each part's, the turned ones each measured turned, and
    # its STEP written of the stored solids, each once.
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 3)
    items, root = nested_kit()

    script, (kit, kit_dir) = built(items, root)

    _held_to_the_script(script, (kit, kit_dir))
    assert kit.said["assembly_step"] is True
    (low, high), volume = _read_back(kit_dir / "assembly.step")
    (its_low, its_high), its_volume = _read_back(script[1] / "assembly.step")
    assert (*low, *high) == pytest.approx((*its_low, *its_high), abs=1e-6)
    assert volume == pytest.approx(its_volume, rel=1e-9)
    text = (kit_dir / "assembly.step").read_text()
    assert text.count("MANIFOLD_SOLID_BREP(") == kit.said["leaves"] == 4
    assert len(kit.parts) > 4
    # Named as the script's whole names its products, groups and parts alike.
    theirs = (script[1] / "assembly.step").read_text()
    assert _products(text) == _products(theirs)
    # Its motion is not measured, and the answer says so and why.
    assert not (kit_dir / "assembly.json").exists()
    assert "no STEP of the whole" not in kit.said["note"]
    assert f"It places {len(kit.parts)} parts, more than the 3" in kit.said["note"]
    assert "so no measured motion is kept" in kit.said["note"]


def _products(step: str) -> list[str]:
    """The names of a STEP file's products, sorted."""
    return sorted(re.findall(r"PRODUCT\('((?:[^']|'')*)'", step))


@measures
def test_a_kit_past_the_parts_the_operator_set_keeps_no_whole_step_and_says_so(built, monkeypatch):
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 3)
    items, root = helpers_kit()

    _script, (kit, kit_dir) = built(items, root, import_kit_whole_max_parts=3)

    assert kit.said["assembly_step"] is False
    assert not (kit_dir / "assembly.step").exists()
    assert (
        f"It places {len(kit.parts)} parts, more than the 3 a whole STEP is written of "
        "(CADLESS_IMPORT_KIT_WHOLE_MAX_PARTS), so no STEP of the whole is kept"
    ) in kit.said["note"]


@measures
def test_a_whole_step_past_the_cap_on_one_file_leaves_the_kit_imported_without_it(
    built, monkeypatch
):
    # The worker's cap on one file, lowered only once the kit's own files are
    # written: the whole's process is held to it, which costs the kit its whole
    # STEP and nothing else.
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 3)
    real = leafwise.write_whole

    def under_a_small_cap(kit, **given):
        monkeypatch.setenv("CADLESS_WORKER_FILE_MAX_BYTES", "4096")
        return real(kit, **given)

    monkeypatch.setattr(leafwise, "write_whole", under_a_small_cap)
    items, root = helpers_kit()

    script, (kit, kit_dir) = built(items, root)

    _held_to_the_script(script, (kit, kit_dir))
    assert kit.said["assembly_step"] is False
    assert not (kit_dir / "assembly.step").exists()
    assert (
        "Its whole STEP could not be written (the whole's STEP was not written: assembly.step "
        "passed the cap of 4096 bytes on one file), so no STEP of the whole is kept; each "
        "solid's STEP is."
    ) in kit.said["note"]
    assert [path.name for path in kit_dir.iterdir() if path.is_dir()] == []


@measures
def test_a_kit_imported_twice_keeps_the_same_whole_step_byte_for_byte(built, monkeypatch):
    # A stored solid's STEP states no time it was written at, so the same solid
    # is the same file; the whole written of those solids states none either.
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 3)
    items, root = helpers_kit()

    _script, (_first, first_dir) = built(items, root)
    time.sleep(1.1)  # the header's time is told to the second
    _script, (_again, again_dir) = built(items, root)

    first = (first_dir / "assembly.step").read_bytes()
    assert b"'1970-01-01T00:00:00'" in first[:400]
    assert (again_dir / "assembly.step").read_bytes() == first


@measures
def test_a_whole_step_that_would_take_the_kit_past_what_an_import_keeps_is_not_kept(
    built, monkeypatch
):
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 3)
    items, root = helpers_kit()
    _script, (kit, kit_dir) = built(items, root)
    assert kit.said["assembly_step"] is True
    kept = sum(path.stat().st_size for path in kit_dir.iterdir())
    whole = (kit_dir / "assembly.step").stat().st_size
    # Room for everything but the last byte of the whole STEP.
    monkeypatch.setattr(leafwise, "MOST_KIT_KEPT_BYTES", kept - 1)

    _script, (again, again_dir) = built(items, root)

    assert again.said["assembly_step"] is False
    assert not (again_dir / "assembly.step").exists()
    assert f"Its whole STEP of {whole} bytes" in again.said["note"]
    assert f"the {kept - 1} bytes an import keeps of a kit" in again.said["note"]


@measures
@pytest.mark.parametrize("whole_most", [WHOLE_MOST_PARTS, 3], ids=["its whole", "part by part"])
def test_a_kit_authored_in_metres_built_leaf_by_leaf_is_its_script_s_build(
    built, monkeypatch, whole_most
):
    # Every measure of the kit is in its own units and every file in
    # millimetres, as a run of its script leaves them: the same solids, each
    # part in the same place, the same volume and box.
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", whole_most)
    items, root = nested_kit()

    script, (kit, kit_dir) = built(items, root, scale=1000.0)

    _held_to_the_script(script, (kit, kit_dir), scale=1000.0)
    assert kit.said["leaves"] == kit.said["leaves_built"] == 4
    # The whole's STEP is in millimetres too, as the script's is, whether one
    # process measured the whole or it was written of the stored solids.
    assert kit.said["assembly_step"] is True
    (low, high), volume = _read_back(kit_dir / "assembly.step")
    (its_low, its_high), its_volume = _read_back(script[1] / "assembly.step")
    assert (*low, *high) == pytest.approx((*its_low, *its_high), abs=1e-3)
    assert volume == pytest.approx(its_volume, rel=1e-9)
    assert high[0] - low[0] > 10000.0
    assert (kit_dir / "assembly.json").exists() is (whole_most == WHOLE_MOST_PARTS)
    # The first solid is the box, ten of the kit's units wide: its STEP, read
    # back, stands ten thousand millimetres wide where its leaf stands.
    (low, high), volume = _read_back(kit_dir / "solid_0.step")
    assert [h - lo for lo, h in zip(low, high, strict=True)] == pytest.approx(
        [10000.0, 6000.0, 4000.0], abs=1e-3
    )
    assert volume == pytest.approx(240.0e9, rel=1e-9)
    # The store keeps each solid in the kit's own units, as it keeps any leaf.
    plan = plan_of(items, root, built.solids, 1000.0)
    assert built.solids.measured(plan.leaves[0].key).volume == pytest.approx(240.0)


def _as_an_earlier_release_keyed_it(store, solids, key: str) -> str:
    """Move the entry under ``key`` to where an engine whose keyed files differed
    filed the same leaf: another key, its record and its rows naming that one."""
    old = hashlib.sha256(b"an earlier toolchain " + key.encode()).hexdigest()
    entry = solids.entry(key)
    meta = json.loads((entry / "meta.json").read_text())
    meta["key"], meta["toolchain"] = old, "an earlier release's"
    where = solids.root / old[:2] / old
    where.parent.mkdir(exist_ok=True)
    shutil.copytree(entry, where)
    (where / "meta.json").write_text(json.dumps(meta, sort_keys=True))
    node = asyncio.run(store.get_node(key))
    files, _measured, meshes = solid_store._kept(where, old)
    asyncio.run(
        store.record_solid_node(
            old,
            doc={"definitions": 4, "kind": "solid", "toolchain": "an earlier release's"},
            recipe=node.recipe,
            params=node.params,
            blobs=solid_store.blobs(old, files, meshes),
        )
    )
    assert asyncio.run(solid_store.retire_solid(store, solids, key))
    return old


@measures
def test_a_store_holding_leaves_keyed_by_an_earlier_release_builds_them_anew_and_lets_those_go(
    built,
):
    # A release that changes a keyed file moves every leaf key: what the store
    # holds under the old keys is found by no kit, served to none, and is
    # collected as any solid no one holds is.
    items, root = _two_leaf_kit()
    _, (_, first) = built(items, root)
    before = _kept_files(first)
    keys = [resolved.key for resolved in plan_of(items, root, built.solids, 1.0).leaves]
    old = [_as_an_earlier_release_keyed_it(built.store, built.solids, key) for key in keys]
    assert [built.solids.entry(key) for key in keys] == [None, None]

    script, (kit, kit_dir) = built(items, root)

    assert kit.said["leaves_built"] == 2
    _held_to_the_script(script, (kit, kit_dir))
    again = _kept_files(kit_dir)
    assert {n for n in before if n.endswith(".glb") and before[n] != again[n]} == set()
    assert all(built.solids.entry(key) is not None for key in [*keys, *old])
    retired = asyncio.run(
        solid_store.collect(
            built.store,
            built.solids,
            grace=3600.0,
            keep_bytes=0,
            now=lambda: time.time() + 7200,
        )
    )
    assert set(old) <= set(retired)
    assert [built.solids.entry(key) for key in old] == [None, None]


@measures
def test_a_member_whose_recipe_builds_two_solids_is_refused_either_way(built):
    two = leaf("two", recipe=TWO, params=_floats(w=2.0))
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))
    root = assembly("kit", [member("box", box), member("two", two, at=[0, 0, 9, 0, 0, 0, 1])])
    items = _items(two, box, root)

    with pytest.raises(RebuildRefused) as refused:
        built(items, root["key"])

    # By its number among the kit's leaves and its item's id.
    assert "leaf 2 of 2 ('two') was not built" in str(refused.value)
    assert "exactly one solid" in str(refused.value)
    ran = worker.run_code(
        flatten(items, root["key"]).code, config=Settings(worker_url="", exec_timeout_secs=120)
    )
    assert not ran.ok and "a leaf builds exactly one solid" in ran.error


@measures
def test_a_kit_sent_again_builds_only_the_leaves_the_store_lacks(built, monkeypatch):
    items, root = nested_kit()
    built(items, root)
    ran = []
    real = worker._build_leaf
    monkeypatch.setattr(worker, "_build_leaf", lambda *a, **k: ran.append(a) or real(*a, **k))

    progress = Progress()
    _, (kit, _) = built(items, root, progress=progress)

    assert ran == []
    assert (kit.said["leaves"], kit.said["leaves_built"]) == (4, 0)
    assert progress.view()["leaves_done"] == 4


@measures
def test_a_kit_whose_leaves_the_store_collected_while_it_was_rebuilt_is_still_imported(
    built, monkeypatch
):
    # The store's own collection, forced as it would run an hour on with the
    # unheld solids over their bytes: every leaf built so far is retired before
    # the whole is put together. Each is built again; the import is not refused
    # for a solid no one could have held.
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))
    pin = leaf("pin", recipe=ROUND, params=_floats(r=2.0))
    root = assembly("kit", [member("box", box), member("pin", pin, at=[0, 0, 9, 0, 0, 0, 1])])
    real = leafwise._Rebuild.leaves
    retired = []

    async def leaves(self):
        had = await real(self)
        retired.extend(
            await solid_store.collect(
                self.store,
                self.solids,
                grace=3600.0,
                keep_bytes=0,
                now=lambda: time.time() + 7200,
            )
        )
        return had

    monkeypatch.setattr(leafwise._Rebuild, "leaves", leaves)

    script, (kit, kit_dir) = built(_items(box, pin, root), root["key"])

    assert len(retired) == 2
    _held_to_the_script(script, (kit, kit_dir))
    assert kit.said["assembly_step"] is True
    assert (kit.said["leaves"], kit.said["leaves_built"]) == (2, 4)


def _two_leaf_kit() -> tuple[dict, str]:
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))
    moved = leaf("moved", recipe=MOVED, params=_floats(w=3.0))
    root = assembly(
        "kit",
        [
            member("box", box),
            member("tab", moved, at=[0, 0, 9, *QUARTER]),
            member("tab2", moved, at=[20, 0, 0, 0, 0, 0, 1]),
        ],
    )
    return _items(box, moved, root), root["key"]


def _asked_of_the_worker(monkeypatch) -> dict:
    """What is asked of the worker from here on: each leaf built, each stored solid
    measured, and each request a kit's rebuild sends by how many solids it carries."""
    asked = {"built": [], "measured": [], "sent": []}
    real_leaf, real_measure, real_items = (
        worker._build_leaf,
        solid_store.measure_solids,
        leafwise.run_items,
    )
    monkeypatch.setattr(
        worker, "_build_leaf", lambda *a, **k: asked["built"].append(a) or real_leaf(*a, **k)
    )
    monkeypatch.setattr(
        solid_store,
        "measure_solids",
        lambda *a, **k: asked["measured"].append(a) or real_measure(*a, **k),
    )
    monkeypatch.setattr(
        leafwise,
        "run_items",
        lambda build, **k: asked["sent"].append(len(build["solids"])) or real_items(build, **k),
    )
    return asked


def _kept_files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def _but_for_its_time(step: bytes) -> bytes:
    """A STEP file less the line its writer stamps with the time it was written."""
    return b"\n".join(line for line in step.split(b"\n") if not line.startswith(b"FILE_NAME("))


@measures
def test_a_kit_whose_leaves_are_stored_is_kept_again_by_copying_with_no_process_a_leaf(
    built, monkeypatch
):
    items, root = _two_leaf_kit()
    _, (_, cold) = built(items, root)
    first = _kept_files(cold)
    asked = _asked_of_the_worker(monkeypatch)

    _, (kit, warm) = built(items, root)

    # One request, the whole's, which carries both solids: none for a leaf.
    assert asked == {"built": [], "measured": [], "sent": [2]}
    assert kit.said["leaves_built"] == 0
    again = _kept_files(warm)
    assert sorted(again) == sorted(first)
    # The whole's STEP is written again by the one process, and carries its time.
    assert {name for name in first if first[name] != again[name]} == {"assembly.step"}


@measures
def test_what_is_kept_of_a_stored_leaf_is_what_a_process_of_its_own_wrote_of_it(built, tmp_path):
    # What an import kept of each solid before the store kept its files: the
    # files one process wrote of the stored solid alone, and what it measured.
    items, root = _two_leaf_kit()
    _, (_, kit_dir) = built(items, root)
    plan = plan_of(items, root, built.solids, 1.0)
    for number, resolved in enumerate(plan.leaves):
        held, _ = built.solids.held(resolved.key, 1 << 24)
        out = tmp_path / f"alone-{number}"
        out.mkdir()
        alone = worker.run_items(
            {
                "name": "",
                "solids": [{"key": resolved.key, "brep": base64.b64encode(held).decode()}],
                "parts": [leafwise._part(0, leafwise._UNTURNED)],
            },
            export_dir=str(out),
            kinds=("glb", "step"),
            check={"order": [0]},
            config=built.cfg,
        )
        assert alone.ok, alone.error
        copied = tmp_path / f"copied-{number}"
        copied.mkdir()
        placed = built.solids.placed(resolved.key, copied)
        assert (kit_dir / f"solid_{number}.glb").read_bytes() == (out / "model.glb").read_bytes()
        kept_step = (kit_dir / f"solid_{number}.step").read_bytes()
        assert kept_step == (copied / "model.step").read_bytes()
        assert _but_for_its_time(kept_step) == _but_for_its_time((out / "model.step").read_bytes())
        assert kept_step != _but_for_its_time(kept_step)
        assert placed.volume == alone.volume
        assert [*placed.box[0], *placed.box[1]] == alone.assembly.placed_boxes[0]


def _as_stored_before_its_files_were_kept(solids: SolidStore, key: str) -> None:
    """Make the entry under ``key`` one an earlier release stored: the solid, its
    meshes and its record, with no STEP and no box."""
    entry = solids.entry(key)
    meta = json.loads((entry / "meta.json").read_text())
    del meta["files"]["model.step"], meta["box"]
    (entry / "model.step").unlink()
    (entry / "meta.json").write_text(json.dumps(meta, sort_keys=True))


@measures
def test_a_leaf_stored_before_its_files_were_kept_has_them_made_once_and_kept(built, monkeypatch):
    items, root = _two_leaf_kit()
    _, (_, cold) = built(items, root)
    first = _kept_files(cold)
    keys = [resolved.key for resolved in plan_of(items, root, built.solids, 1.0).leaves]
    for key in keys:
        _as_stored_before_its_files_were_kept(built.solids, key)
        assert built.solids.placed(key, cold) is None
    asked = _asked_of_the_worker(monkeypatch)

    _, (kit, filled) = built(items, root)

    # Each stored solid measured once more, none built; then the whole's request.
    assert (asked["built"], len(asked["measured"]), asked["sent"]) == ([], 2, [2])
    assert kit.said["leaves_built"] == 0
    again = _kept_files(filled)
    assert sorted(again) == sorted(first)
    for name, data in first.items():
        if name.endswith(".step"):
            assert _but_for_its_time(again[name]) == _but_for_its_time(data), name
        else:
            assert again[name] == data, name
    for key in keys:
        node = asyncio.run(built.store.get_node(key))
        assert sorted(blob.kind for blob in node.blobs) == ["brep", "glb", "glb", "glb", "step"]

    asked["measured"].clear(), asked["sent"].clear()
    _, (_, third) = built(items, root)
    assert (asked["built"], asked["measured"], asked["sent"]) == ([], [], [2])
    assert {n for n, d in _kept_files(third).items() if d != again[n]} == {"assembly.step"}


def test_the_budgets_an_import_rebuilds_a_kit_under():
    # policy lock. A kit's budget is hours by default, where a step's is
    # minutes: several times what the larger measured kit takes from an empty
    # store. Lower, that kit is refused on its first import; higher, one
    # sender holds a worker's turns for longer.
    assert KIT_BUDGET_SECS == 6 * 3600
    assert KIT_BUDGET_SECS > IMPORT_BUDGET_SECS
    # policy lock. The whole is put together in one process only for as many
    # parts as a step kept in part files may have: that process writes a file
    # of each part. Higher, every import of a large kit starts a process it
    # cannot finish.
    assert WHOLE_MOST_PARTS == MOST_PARTS == 64
    # policy lock. A whole STEP is written from stored solids for every part a
    # kit may place, of no more solid bytes a request than a measurement
    # carries, in a process given a measurement's memory: about what that
    # memory writes a whole of. Higher bytes alone, a kit past what the memory
    # writes is sent, holding the api's memory and the worker for a file it
    # does not get; higher memory, one kit's whole takes more of the worker.
    limits = Settings(_env_file=None)
    assert limits.import_kit_whole_max_parts == MOST_PLACED_PARTS == 2000
    assert limits.worker_whole_max_bytes == limits.worker_measure_max_bytes == 16 * 1024**2
    assert limits.worker_whole_memory_bytes == limits.worker_measure_memory_bytes == 512 * 1024**2
    # policy lock. A kit's files are held to a ceiling of their own, eight
    # times what a package may bring: the larger measured kit keeps more than a
    # package's 128 MiB. Lower, that kit is refused once built; higher, one
    # import may leave more than a gibibyte on the data volume.
    assert MOST_KIT_KEPT_BYTES == 1024**3


# --- with no worker: what refuses a kit before, and between, its leaves ------------------


#: What an import has to rebuild a kit where nothing is set.
KIT_BUDGET_SECS = Settings().import_kit_budget_secs


def _plan(leaves: int) -> leafwise.KitPlan:
    """A plan of ``leaves`` leaves nothing here builds, each placed once."""
    keyed = tuple(
        ResolvedLeaf(f"{n:064x}", f"{n:064x}", BOX, {"w": float(n)}, {"w": "float"})
        for n in range(leaves)
    )
    parts = tuple(
        {
            "name": f"p{n}",
            "path": [],
            "group_ids": [],
            "color": None,
            "solid": n,
            "location": [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0],
        }
        for n in range(leaves)
    )
    return leafwise.KitPlan(keyed, tuple(f"item-{n}" for n in range(leaves)), parts, {})


def _rebuilt(plan, tmp_path, **given):
    cfg = Settings(worker_url="http://127.0.0.1:9", data_dir=tmp_path)
    return asyncio.run(
        rebuild_kit(
            plan, tmp_path, store=None, solids=SolidStore.for_settings(cfg), settings=cfg, **given
        )
    )


def test_a_root_of_one_solid_has_no_plan_its_script_is_run():
    box = leaf("box", recipe=BOX, params=_floats(w=10.0))

    assert plan_of(_items(box), box["key"], solids=None, scale=1.0) is None


def test_a_kit_of_more_solids_than_an_import_keeps_files_of_is_refused_before_its_first(tmp_path):
    with pytest.raises(RebuildRefused) as refused:
        _rebuilt(_plan(1000), tmp_path)

    assert refused.value.too_large
    assert "1000 distinct solids would be kept in 2003 files" in str(refused.value)
    assert not list(tmp_path.iterdir())


def test_a_kit_past_its_budget_starts_no_further_leaf_and_says_what_is_kept(tmp_path):
    ticks = iter([0.0, KIT_BUDGET_SECS + 1.0])

    with pytest.raises(RebuildRefused) as refused:
        _rebuilt(_plan(3), tmp_path, clock=lambda: next(ticks))

    assert refused.value.too_large
    assert "before leaf 1 of 3 ('item-0'): 0 of its 3 leaves are kept" in str(refused.value)
    assert "sending the package again goes on from here" in str(refused.value)


def test_a_kit_on_a_machine_that_is_closing_starts_no_further_leaf(tmp_path):
    async def closing():
        event = asyncio.Event()
        event.set()
        cfg = Settings(worker_url="http://127.0.0.1:9", data_dir=tmp_path)
        await rebuild_kit(
            _plan(2),
            tmp_path,
            store=None,
            solids=SolidStore.for_settings(cfg),
            settings=cfg,
            closing=event,
        )

    with pytest.raises(RebuildUnavailable) as stopped:
        asyncio.run(closing())

    assert stopped.value.transient


def test_a_kit_placing_one_part_has_no_plan_its_script_is_run():
    # One leaf, which one process builds: planned, it was kept as a solid, a
    # placement and a whole where a run of its script keeps one part's files.
    tab = leaf("tab", recipe=MOVED, params=_floats(w=3.0))
    root = assembly("solo", [member("only", tab, at=[1, 2, 3, *ODD])])
    keyed = SimpleNamespace(key_of=lambda recipe, params, types, toolchains: "a" * 64)

    assert plan_of(_items(tab, root), root["key"], keyed, 1.0) is None


def test_a_kit_s_directory_is_a_leftover_only_once_no_rebuild_of_it_can_be_running(
    tmp_path, monkeypatch
):
    # A kit's directory stands for as long as the kit's budget before the
    # import any staged package has: removed at a staged import's age, a start
    # of another process would take a rebuild's files from under it.
    monkeypatch.setattr(importer.settings, "data_dir", tmp_path)
    monkeypatch.setattr(importer.settings, "import_kit_budget_secs", 5000.0)
    kit, old_kit = importer.kit_directory(), importer.kit_directory()
    staged = tmp_path / ".importing" / f"{importer.STAGED_PREFIX}other"
    staged.mkdir()
    now = time.time()
    past_a_package = now - importer.LEFTOVER_AGE_SECS - 60
    os.utime(kit, (past_a_package, past_a_package))
    os.utime(staged, (past_a_package, past_a_package))
    os.utime(old_kit, (past_a_package - 5000, past_a_package - 5000))

    removed = importer.remove_import_leftovers()

    assert sorted(removed) == sorted([old_kit, staged])
    assert kit.is_dir()


# --- with a stand-in for the worker: what each leaf's turn checks ---------------------------


def _mesh(triangles: int = 1) -> bytes:
    """A binary glTF drawing ``triangles`` triangles as one primitive."""
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return scene_mesh._written(points, None, np.tile(np.arange(3), triangles))


class _Kept:
    """A stand-in for the solid store and its database: what is stored, and each
    use recorded."""

    def __init__(self) -> None:
        self.solids: dict[str, bytes] = {}
        self.touched: list[list[str]] = []
        self.refused: str | None = None
        #: The keys stored as an earlier release stored them: with no files to place by.
        self.bare: set[str] = set()
        self.completed: list[str] = []
        self.mesh = _mesh()

    def placed(self, key, into):
        if key not in self.solids or key in self.bare:
            return None
        (into / "model.glb").write_bytes(self.mesh)
        (into / "model.step").write_bytes(b"a step\n")
        return solid_store.Placed(1.0, ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))

    def held(self, key, most):
        found = self.solids.get(key)
        return None if found is None else (found, None)

    async def touch_nodes(self, keys):
        self.touched.append(list(keys))


class _Worker:
    """A stand-in for the worker: each request recorded, a leaf's files written as a
    worker writes them. ``answers`` may change what one leaf's request is answered."""

    def __init__(self, brep: bytes = b"a solid") -> None:
        self.asked: list[dict] = []
        self.brep = brep
        self.answers: dict[str, object] = {}
        #: What is said of a leaf each time it is sent, first first: merged into
        #: what the worker says of it, and nothing is written of one with an error.
        self.fate: dict[str, list[dict]] = {}
        self.during = lambda: None
        #: What a request for the whole's STEP is answered, where it is not written;
        #: or what leaves something else in its directory and answers.
        self.whole = None

    def run_leaves(self, leaves, *, export_dir, config, wall, lasting, alone):
        """One request of leaves to build: each written as a worker writes it, unless
        ``answers`` changes what a request of that one leaf is answered."""
        out, every = Path(export_dir), []
        for place, sent in enumerate(leaves):
            key = sent["key"]
            self.asked.append(
                {"key": key, "built": True, "wall": wall, "kit": True, "alone": alone}
                | {"beside": len(leaves), "lasting": lasting}
            )
            said = {"key": key, "hit": False, "error": None, "toolchain": None}
            said |= {"again": None, "peak": None}
            changed = self.answers.get(key)
            if callable(changed) and len(leaves) == 1:
                return changed(worker.ExecResult(ok=True, solids=[said]), said)
            if self.fate.get(key):
                said |= self.fate[key].pop(0)
            if said["error"] is None:
                (out / leaf_file(place)).write_bytes(self.brep)
            every.append(said)
        self.during()
        return worker.ExecResult(ok=all(said["error"] is None for said in every), solids=every)

    def write_whole(self, kit, *, export_dir, scale, config, wall):
        """The whole's STEP written as a worker writes it, unless ``whole`` is what it
        answers instead."""
        self.asked.append(
            {"whole": [len(data) for data in kit["solids"]], "parts": len(kit["parts"])}
            | {"wall": wall, "scale": scale, "built": False, "key": None, "kit": True}
        )
        if callable(self.whole):
            return self.whole(Path(export_dir))
        if self.whole is not None:
            return self.whole
        (Path(export_dir) / ASSEMBLY_FILES["assembly_step"]).write_bytes(b"the whole\n")
        return worker.ExecResult(ok=True)

    def run_items(self, build, *, export_dir, kinds, check, config, wall, kit):
        key = build["solids"][0]["key"]
        built = "recipe" in build["solids"][0]
        self.asked.append({"key": key, "built": built, "wall": wall, "kinds": kinds, "kit": kit})
        self.asked[-1]["scale"] = build.get("export_scale")
        out = Path(export_dir)
        if len(build["solids"]) > 1 or kinds == ("step",):
            (out / ASSEMBLY_FILES["assembly_step"]).write_bytes(b"the whole\n")
            return worker.ExecResult(ok=True, volume=1.0, bbox=(1.0, 1.0, 1.0))
        said = {"key": key, "hit": not built, "error": None, "toolchain": None}
        result = worker.ExecResult(
            ok=True,
            volume=1.0,
            bbox=(1.0, 1.0, 1.0),
            solids=[said],
            assembly=SimpleNamespace(placed_boxes=[[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]),
        )
        changed = self.answers.get(key)
        if callable(changed):
            return changed(result, said)
        if built:
            (out / leaf_file(0)).write_bytes(self.brep)
        return result


@pytest.fixture
def stood_in(tmp_path, monkeypatch):
    """A kit rebuilt against stand-ins for the worker and the store:
    ``rebuild(plan, **settings) -> KitBuilt``, with the stand-ins on it."""
    kept, stand_in = _Kept(), _Worker()

    async def stored_all(store, solids, built, toolchains):
        answers = []
        for file, leaf_, _built_on in built:
            if kept.refused is None:
                kept.solids[leaf_.key] = file.read_bytes()
            answers.append(kept.refused)
        return answers

    async def completed(store, solids, key, **leaf_):
        kept.completed.append(key)
        kept.bare.discard(key)
        return True

    monkeypatch.setattr(leafwise, "run_items", stand_in.run_items)
    monkeypatch.setattr(leafwise, "run_leaves", stand_in.run_leaves)
    monkeypatch.setattr(leafwise, "write_whole", stand_in.write_whole)
    monkeypatch.setattr(leafwise, "_stored_all", stored_all)
    # A leaf a request, as these read what is asked and answered of each.
    monkeypatch.setattr(leafwise, "ROUND_MOST", 1)
    monkeypatch.setattr(leafwise, "complete_solid", completed)
    monkeypatch.setattr(leafwise, "_write_motion", lambda result, parts, directory: None)
    made = iter(range(100))

    def rebuild(plan, clock=time.monotonic, progress=None, **given):
        cfg = Settings(worker_url="http://127.0.0.1:9", data_dir=tmp_path, **given)
        out = tmp_path / f"kit-{next(made)}"
        out.mkdir()
        return asyncio.run(
            rebuild_kit(
                plan, out, store=kept, solids=kept, settings=cfg, clock=clock, progress=progress
            )
        )

    rebuild.kept, rebuild.worker = kept, stand_in
    return rebuild


def test_a_kit_s_requests_say_they_are_a_kit_s_and_a_stored_leaf_s_use_is_recorded(stood_in):
    plan = _plan(2)
    stood_in.kept.solids[plan.leaves[0].key] = b"stored before"

    kit = stood_in(plan)

    assert (kit.said["leaves"], kit.said["leaves_built"]) == (2, 1)
    # The first was copied from the store, with nothing asked of the worker, and
    # said to be used; only the second was built.
    assert [(a["key"], a["built"], a["kit"]) for a in stood_in.worker.asked[:1]] == [
        (plan.leaves[1].key, True, True)
    ]
    assert [plan.leaves[0].key] in stood_in.kept.touched
    assert [plan.leaves[1].key] not in stood_in.kept.touched


def test_a_leaf_stored_without_the_files_that_place_it_has_them_made_and_is_not_built(stood_in):
    plan = _plan(2)
    for resolved in plan.leaves:
        stood_in.kept.solids[resolved.key] = b"stored before"
    stood_in.kept.bare.add(plan.leaves[1].key)

    kit = stood_in(plan)

    assert stood_in.kept.completed == [plan.leaves[1].key]
    assert kit.said["leaves_built"] == 0
    assert not any(asked["built"] for asked in stood_in.worker.asked)
    assert [plan.leaves[1].key] in stood_in.kept.touched


def test_a_leaf_the_store_keeps_no_files_of_once_it_is_built_is_refused(stood_in):
    plan = _plan(1)
    stood_in.kept.bare.add(plan.leaves[0].key)

    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan)

    assert "the store keeps no mesh and STEP of leaf 1 of 1 ('item-0')" in str(refused.value)
    assert len(stood_in.worker.asked) == 1


def test_a_kit_in_other_units_has_each_stored_solid_s_files_written_at_its_scale(
    stood_in, monkeypatch
):
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 0)
    monkeypatch.setattr(leafwise, "ROUND_MOST", 16)
    plan = _plan(3)
    moved = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0]
    plan = dataclasses.replace(
        plan, scale=25.4, parts=tuple({**part, "location": moved} for part in plan.parts)
    )
    for resolved in plan.leaves[:2]:
        stood_in.kept.solids[resolved.key] = b"stored before"
    written = []

    def measure_each(solids, part, *, into, scale, config, wall, kit):
        written.append((list(solids), scale, kit))
        for held in into:
            for name, data in (("model.glb", _mesh()), ("model.step", b"a step\n")):
                with open(os.open(name, os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=held), "wb") as out:
                    out.write(data)
        inch = [0.0, 0.0, 0.0, 25.4, 25.4, 25.4]
        measured = SimpleNamespace(placed_boxes=[inch])
        return [worker.ExecResult(ok=True, volume=1.0, assembly=measured) for _ in solids]

    monkeypatch.setattr(leafwise, "measure_each", measure_each)

    kit = stood_in(plan)

    # Only the leaf the store lacked was built; then one request wrote the
    # files of all three at the kit's scale, with none copied from the store.
    assert [a["key"] for a in stood_in.worker.asked if a["built"]] == [plan.leaves[2].key]
    assert written == [([b"stored before", b"stored before", b"a solid"], 25.4, True)]
    assert kit.said["leaves_built"] == 1
    # Each part stands where it stood, in millimetres; the kit's measures are in its units.
    assert [part["location"][3::4] for part in kit.parts] == [[25.4, 50.8, 76.19999999999999]] * 3
    assert kit.volume == 3.0
    assert kit.bbox == pytest.approx((1.0, 1.0, 1.0))


def test_a_solid_whose_files_were_not_written_in_company_has_them_written_alone(
    stood_in, monkeypatch
):
    # The solids of one request share its clock: the one it cut is no solid
    # that cannot be written, and refused the import of a kit each of whose
    # solids is written well within the clock by itself.
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 0)
    monkeypatch.setattr(leafwise, "ROUND_MOST", 16)
    plan = dataclasses.replace(_plan(3), scale=25.4)
    for resolved, solid in zip(plan.leaves, (b"one", b"slow", b"two"), strict=True):
        stood_in.kept.solids[resolved.key] = solid
    requests = []

    def measure_each(solids, part, *, into, scale, config, wall, kit):
        requests.append(list(solids))
        results = []
        for solid, held in zip(solids, into, strict=True):
            if solid == b"slow" and len(solids) > 1:
                cut = "the clock ran out before this solid was measured"
                results.append(worker.ExecResult(ok=False, timed_out=True, error=cut))
                continue
            for name, data in (("model.glb", _mesh()), ("model.step", b"a step\n")):
                with open(os.open(name, os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=held), "wb") as out:
                    out.write(data)
            measured = SimpleNamespace(placed_boxes=[[0.0, 0.0, 0.0, 25.4, 25.4, 25.4]])
            results.append(worker.ExecResult(ok=True, volume=1.0, assembly=measured))
        return results

    monkeypatch.setattr(leafwise, "measure_each", measure_each)

    kit = stood_in(plan)

    assert requests == [[b"one", b"slow", b"two"], [b"slow"]]
    assert kit.volume == 3.0


def test_a_kit_in_other_units_counts_each_leaf_as_it_is_kept(stood_in, monkeypatch):
    # Its leaves were counted only as their files were written at its scale,
    # once every one had been built: for all the hours of building, the job
    # said none was done, and a kit cut short said none was kept.
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 0)
    monkeypatch.setattr(leafwise, "ROUND_MOST", 2)
    plan = dataclasses.replace(_plan(5), scale=25.4)
    stood_in.kept.solids[plan.leaves[0].key] = b"stored before"
    progress, seen = Progress(), []
    stood_in.worker.during = lambda: seen.append(progress.view())

    def measure_each(solids, part, *, into, scale, config, wall, kit):
        seen.append(progress.view())
        for held in into:
            for name, data in (("model.glb", _mesh()), ("model.step", b"a step\n")):
                with open(os.open(name, os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=held), "wb") as out:
                    out.write(data)
        measured = SimpleNamespace(placed_boxes=[[0.0, 0.0, 0.0, 25.4, 25.4, 25.4]])
        return [worker.ExecResult(ok=True, volume=1.0, assembly=measured) for _ in solids]

    monkeypatch.setattr(leafwise, "measure_each", measure_each)

    stood_in(plan, progress=progress)

    # One found in the store; two rounds of two built; then their files, in three requests.
    assert [(view["phase"], view["leaves_done"], view["leaves_built"]) for view in seen] == [
        ("building", 1, 0),
        ("building", 3, 2),
        ("writing files", 5, 4),
        ("writing files", 5, 4),
        ("writing files", 5, 4),
    ]


@pytest.mark.parametrize("scale", [1.0, 25.4], ids=["millimetres", "other units"])
def test_a_worker_of_an_earlier_release_is_named_as_what_keeps_a_kit_from_being_built(
    stood_in, scale
):
    # Told only that the worker gave no result, an operator who had updated the
    # API alone waited for a worker that would never build a leaf.
    plan = dataclasses.replace(_plan(2), scale=scale)
    no_route = "the worker is of a release that cannot do this: HTTP Error 404: Not Found"
    stood_in.worker.answers[plan.leaves[0].key] = lambda result, said: worker.ExecResult(
        ok=False, unavailable=True, error=no_route
    )

    with pytest.raises(RebuildUnavailable) as refused:
        stood_in(plan)

    assert str(refused.value) == (
        "leaf 1 of 2 ('item-0') could not be built: the build worker runs an earlier release "
        "than this API, one that cannot build a kit leaf by leaf: update the worker and the "
        "API together"
    )
    assert not refused.value.transient


def test_a_solid_whose_files_are_not_written_at_the_kit_s_scale_refuses_the_import(
    stood_in, monkeypatch
):
    plan = dataclasses.replace(_plan(2), scale=1000.0)
    failed = worker.ExecResult(ok=False, error="the parts sent cannot be measured: no")
    monkeypatch.setattr(leafwise, "measure_each", lambda solids, part, **_: [failed] * len(solids))

    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan)

    assert (
        "the files of leaf 1 of 2 ('item-0') could not be written: the parts sent cannot be"
        in str(refused.value)
    )
    assert len(stood_in.kept.solids) == 2


_KILLED = (
    "SIGSEGV: a crash, or past its memory limit; it had reached 1465 MiB of memory, "
    "where a leaf may take 1024 MiB past the kernel it loads and this worker is given "
    "4096 MiB in all"
)


def test_a_request_carries_a_round_of_leaves_and_the_job_says_which_are_in_flight(
    stood_in, monkeypatch
):
    monkeypatch.setattr(leafwise, "ROUND_MOST", 3)
    progress, seen = Progress(), []
    stood_in.worker.during = lambda: seen.append(progress.view())

    kit = stood_in(_plan(5), progress=progress)

    asked = [a for a in stood_in.worker.asked if a["built"]]
    assert [(a["beside"], a["alone"], a["lasting"]) for a in asked] == [
        (3, False, leafwise.ROUND_SECS)
    ] * 3 + [(2, False, leafwise.ROUND_SECS)] * 2
    assert [view["leaves_in_flight"] for view in seen] == [
        [{"index": n + 1, "id": f"item-{n}"} for n in (0, 1, 2)],
        [{"index": n + 1, "id": f"item-{n}"} for n in (3, 4)],
    ]
    assert [(view["leaves_done"], view["leaf"]["index"]) for view in seen] == [(0, 1), (3, 4)]
    assert "leaves_in_flight" not in progress.view()
    assert (kit.said["leaves"], kit.said["leaves_built"]) == (5, 5)


def test_a_leaf_killed_for_memory_beside_others_is_built_once_more_alone(stood_in, monkeypatch):
    monkeypatch.setattr(leafwise, "ROUND_MOST", 3)
    plan = _plan(3)
    stood_in.worker.fate[plan.leaves[1].key] = [{"error": _KILLED, "again": "memory"}]

    kit = stood_in(plan)

    asked = [(a["key"], a["beside"], a["alone"]) for a in stood_in.worker.asked if a["built"]]
    assert asked == [(leaf_.key, 3, False) for leaf_ in plan.leaves] + [
        (plan.leaves[1].key, 1, True)
    ]
    assert stood_in.worker.asked[3]["lasting"] is None
    assert kit.said["leaves_built"] == 3


@pytest.mark.parametrize("again", ["memory", None], ids=["said worth another try", "said final"])
def test_only_a_leaf_s_failure_alone_refuses_the_import_and_names_its_memory(
    stood_in, monkeypatch, again
):
    monkeypatch.setattr(leafwise, "ROUND_MOST", 3)
    plan = _plan(3)
    stood_in.worker.fate[plan.leaves[1].key] = [
        {"error": _KILLED, "again": "memory"},
        {"error": _KILLED, "again": again},
    ]

    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan)

    # Its number, its id, what it had reached and what a leaf may take.
    assert str(refused.value).startswith(
        "leaf 2 of 3 ('item-1') was not built: SIGSEGV: a crash, or past its memory limit; "
        "it had reached 1465 MiB of memory, where a leaf may take 1024 MiB"
    )
    # Tried twice and no more, the second time alone; the others are kept.
    assert [a["alone"] for a in stood_in.worker.asked if a["key"] == plan.leaves[1].key] == [
        False,
        True,
    ]
    assert sorted(stood_in.kept.solids) == [plan.leaves[0].key, plan.leaves[2].key]


def test_a_leaf_s_own_failure_beside_others_refuses_at_once_with_the_others_stored(
    stood_in, monkeypatch
):
    monkeypatch.setattr(leafwise, "ROUND_MOST", 3)
    plan = _plan(3)
    stood_in.worker.fate[plan.leaves[0].key] = [{"error": "ValueError: no", "again": None}]

    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan)

    assert "leaf 1 of 3 ('item-0') was not built: ValueError: no" in str(refused.value)
    assert len(stood_in.worker.asked) == 3
    assert sorted(stood_in.kept.solids) == [plan.leaves[1].key, plan.leaves[2].key]


def test_leaves_a_request_did_not_reach_are_sent_again_in_their_order_not_alone(
    stood_in, monkeypatch
):
    monkeypatch.setattr(leafwise, "ROUND_MOST", 3)
    plan = _plan(4)
    later = {"error": "this request ended before the leaf was started", "again": "later"}
    for resolved in plan.leaves[1:3]:
        stood_in.worker.fate[resolved.key] = [dict(later)]

    kit = stood_in(plan)

    asked = [(a["key"][-1], a["beside"], a["alone"]) for a in stood_in.worker.asked if a["built"]]
    assert asked == [("0", 3, False), ("1", 3, False), ("2", 3, False)] + [
        ("1", 3, False),
        ("2", 3, False),
        ("3", 3, False),
    ]
    assert kit.said["leaves_built"] == 4


def test_a_worker_that_starts_none_of_a_round_is_not_asked_for_ever(stood_in, monkeypatch):
    monkeypatch.setattr(leafwise, "ROUND_MOST", 2)
    plan = _plan(2)
    for resolved in plan.leaves:
        stood_in.worker.fate[resolved.key] = [{"error": "not started", "again": "later"}] * 9

    with pytest.raises(RebuildUnavailable, match="started none of the 2 leaves"):
        stood_in(plan)

    assert len(stood_in.worker.asked) == 2


@pytest.mark.parametrize(
    "answer",
    [
        lambda result, said: result.__class__(ok=True, solids=[{**said, "key": "f" * 64}]),
        lambda result, said: result.__class__(ok=True, solids=[{**said, "hit": True}]),
        lambda result, said: result.__class__(ok=True, solids=[said, said]),
    ],
    ids=["another key", "said to be stored already", "two solids"],
)
def test_a_leaf_the_worker_does_not_say_it_built_under_its_key_is_refused(stood_in, answer):
    plan = _plan(2)
    stood_in.worker.answers[plan.leaves[1].key] = answer

    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan)

    assert "leaf 2 of 2 ('item-1') was not built: the worker did not say why" in str(refused.value)
    assert list(stood_in.kept.solids) == [plan.leaves[0].key]


def test_a_recipe_s_own_error_is_told_short_and_with_nothing_a_terminal_acts_on(stood_in):
    plan = _plan(1)
    raised = "ValueError: boom\nforged line \x1b[31m " + "Z" * 5000
    stood_in.worker.answers[plan.leaves[0].key] = lambda result, said: result.__class__(
        ok=False, solids=[{**said, "error": raised}]
    )

    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan)

    told = str(refused.value)
    assert told.startswith("leaf 1 of 1 ('item-0') was not built: ValueError: boom\\nforged line")
    assert "\n" not in told and "\x1b" not in told
    assert len(told) <= len("leaf 1 of 1 ('item-0') was not built: ") + TOLD_MOST


def test_a_leaf_that_ran_out_of_a_clock_the_budget_cut_is_the_kit_being_too_large(stood_in):
    plan = _plan(2)
    late = lambda result, said: result.__class__(  # noqa: E731
        ok=False, timed_out=True, solids=[{**said, "error": "timed out"}]
    )
    stood_in.worker.answers[plan.leaves[1].key] = late
    # The budget has 40 s left when the second leaf's turn comes: its clock is
    # those 40 s, not the bake clock's 300. The clock is read as each leaf is
    # looked for in the store, then as each is sent.
    ticks = iter([0.0, 10.0, 10.0, 10.0, KIT_BUDGET_SECS - 40.0])

    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan, clock=lambda: next(ticks))

    assert [asked["wall"] for asked in stood_in.worker.asked] == [300.0, 40.0]
    assert "leaf 2 of 2 ('item-1') did not build within 40 s" in str(refused.value)
    assert refused.value.too_large

    # On its whole clock, running out is the leaf's failure, a 400.
    stood_in.worker.asked.clear()
    with pytest.raises(RebuildRefused) as refused:
        stood_in(plan)

    assert "did not build within 300 s" in str(refused.value)
    assert not refused.value.too_large


def test_a_kit_s_budget_is_the_operator_s_setting(stood_in):
    ticks = iter([0.0, 50.0, 50.0, 50.0, 101.0])

    with pytest.raises(RebuildRefused) as refused:
        stood_in(_plan(2), clock=lambda: next(ticks), import_kit_budget_secs=100.0)

    assert refused.value.too_large
    assert "longer than the 100 s an import is given, before leaf 2 of 2" in str(refused.value)
    assert [asked["wall"] for asked in stood_in.worker.asked] == [50.0]


def test_a_kit_s_files_are_held_to_their_ceiling_at_each_leaf_not_after_the_last(
    stood_in, monkeypatch
):
    monkeypatch.setattr(leafwise, "MOST_KIT_KEPT_BYTES", 2 * len(_mesh()) + 10)

    with pytest.raises(RebuildRefused) as refused:
        stood_in(_plan(4))

    assert refused.value.too_large
    assert "by leaf 2 of 4 ('item-1') this kit's solids came to" in str(refused.value)
    assert len(stood_in.worker.asked) == 2


def test_a_leaf_whose_solid_is_past_what_is_stored_is_refused_at_its_turn_with_the_limit(
    stood_in,
):
    stood_in.worker.brep = b"s" * 2048

    with pytest.raises(RebuildRefused) as refused:
        stood_in(_plan(3), worker_measure_max_bytes=1024)

    assert refused.value.too_large
    assert (
        "leaf 1 of 3 ('item-0') is a solid of 2048 bytes, and no solid past 1024 bytes is "
        "stored or measured (CADLESS_WORKER_MEASURE_MAX_BYTES"
    ) in str(refused.value)
    assert len(stood_in.worker.asked) == 1 and not stood_in.kept.solids


def test_a_leaf_of_more_faces_than_the_whole_places_is_refused_at_its_turn(stood_in, monkeypatch):
    # A face is a primitive in the mesh the kernel writes of a solid.
    real = scene_mesh._drawn
    monkeypatch.setattr(scene_mesh, "_drawn", lambda document: real(document, most_uses=0))

    with pytest.raises(RebuildRefused) as refused:
        stood_in(_plan(3))

    assert refused.value.too_large
    assert (
        "the mesh of leaf 1 of 3 ('item-0') cannot be placed in the kit's whole: "
        "a glTF draws more than 0 primitives"
    ) in str(refused.value)
    assert len(stood_in.worker.asked) == 1


def test_every_leaf_of_a_kit_is_kept_fresh_for_as_long_as_its_rebuild_runs(stood_in, monkeypatch):
    # The store retires a solid no one holds once it is unused for its grace,
    # and a kit's leaves are held by no one: each is recorded as used several
    # times within the grace, however long one leaf takes, and no longer than
    # the rebuild runs.
    monkeypatch.setattr(leafwise, "_FRESH_PER_GRACE", 1200)  # every 0.05 s of a 60 s grace
    plan = _plan(2)
    every = [leaf_.key for leaf_ in plan.leaves]

    def slow(result, said):
        time.sleep(0.5)
        return worker.ExecResult(ok=False, solids=[{**said, "error": "no"}])

    stood_in.worker.answers[plan.leaves[1].key] = slow

    with pytest.raises(RebuildRefused):
        stood_in(plan, solid_store_grace_secs=60.0)

    during = stood_in.kept.touched.count(every)
    assert during >= 4
    time.sleep(0.2)
    assert stood_in.kept.touched.count(every) == during


def test_a_leaf_the_store_let_go_of_before_the_whole_is_built_again_not_refused(
    stood_in, monkeypatch
):
    plan = _plan(2)
    kept, asked = stood_in.kept, stood_in.worker.asked
    first = plan.leaves[0].key
    real = stood_in.worker.run_leaves

    def collected_after_the_last_leaf(leaves, **given):
        try:
            return real(leaves, **given)
        finally:
            if len(asked) == 2:
                del kept.solids[first]

    monkeypatch.setattr(leafwise, "run_leaves", collected_after_the_last_leaf)

    kit = stood_in(plan)

    assert kit.said["assembly_step"] is True
    # Both leaves, the first again, then the whole from the two.
    assert [(a["key"], a["built"]) for a in asked[:3]] == [
        (first, True),
        (plan.leaves[1].key, True),
        (first, True),
    ]
    assert kit.said["leaves_built"] == 3


@pytest.mark.parametrize(
    ("parts", "cap", "why"),
    [
        (3, 16 * 1024 * 1024, None),
        (
            WHOLE_MOST_PARTS + 1,
            16 * 1024 * 1024,
            "It places 65 parts, more than the 64 one process measures the motion between",
        ),
        (3, 16, "Its solids hold more than the 16 bytes one measurement carries"),
    ],
    ids=["small", "too many parts", "too many bytes"],
)
def test_the_note_says_why_no_motion_is_measured_and_the_whole_step_is_still_kept(
    stood_in, parts, cap, why
):
    stood_in.worker.brep = b"s" * 8

    kit = stood_in(_plan(parts), worker_measure_max_bytes=cap)

    wholes = [asked for asked in stood_in.worker.asked if "whole" in asked]
    assert kit.said["assembly_step"] is True
    assert "no STEP of the whole" not in kit.said["note"]
    if why is None:
        assert "no measured motion" not in kit.said["note"]
        assert wholes == []
    else:
        assert f"{why}, so no measured motion is kept" in kit.said["note"]
        assert "its whole STEP is written from its stored solids" in kit.said["note"]
        # One request, of each distinct solid once, on the clock a leaf has.
        assert [(asked["whole"], asked["parts"]) for asked in wholes] == [([8] * parts, parts)]
        assert wholes[0]["wall"] == 300.0 and wholes[0]["scale"] == 1.0


@pytest.mark.parametrize(
    ("limits", "why"),
    [
        (
            {"import_kit_whole_max_parts": 64},
            "It places 65 parts, more than the 64 a whole STEP is written of "
            "(CADLESS_IMPORT_KIT_WHOLE_MAX_PARTS)",
        ),
        (
            {"worker_whole_max_bytes": 519},
            "Its solids hold more than the 519 bytes a whole STEP is written from "
            "(CADLESS_WORKER_WHOLE_MAX_BYTES, set on the API and the worker alike)",
        ),
    ],
    ids=["parts", "bytes"],
)
def test_a_kit_past_what_the_operator_set_for_a_whole_keeps_none_and_asks_no_worker(
    stood_in, limits, why
):
    stood_in.worker.brep = b"s" * 8

    kit = stood_in(_plan(WHOLE_MOST_PARTS + 1), **limits)

    assert kit.said["assembly_step"] is False
    assert f"{why}, so no STEP of the whole is kept; each solid's STEP is." in kit.said["note"]
    assert not any("whole" in asked for asked in stood_in.worker.asked)


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (
            worker.ExecResult(
                ok=False, error="ended on SIGSEGV: a crash, or past its memory limit"
            ),
            "Its whole STEP could not be written (ended on SIGSEGV: a crash, or past its "
            "memory limit)",
        ),
        (
            worker.ExecResult(ok=False, timed_out=True, error="execution exceeded 300s"),
            "Its whole STEP was not written within 300 s",
        ),
        (worker.ExecResult(ok=True), "Its whole STEP could not be written (the worker left none)"),
    ],
    ids=["failed", "late", "nothing written"],
)
def test_a_whole_step_the_worker_did_not_write_leaves_the_kit_imported_without_it(
    stood_in, answer, why
):
    stood_in.worker.whole = answer

    kit = stood_in(_plan(WHOLE_MOST_PARTS + 1))

    assert kit.said["assembly_step"] is False
    assert f"{why}, so no STEP of the whole is kept; each solid's STEP is." in kit.said["note"]
    assert len(kit.parts) == WHOLE_MOST_PARTS + 1


def test_a_link_left_where_the_whole_step_goes_is_not_kept_as_the_kit_s(stood_in, tmp_path):
    # What is taken out of staging is a file; held to it here as well, so that
    # nothing put in its place before it is kept is kept as the kit's.
    elsewhere = tmp_path / "elsewhere.step"
    elsewhere.write_bytes(b"another file\n")

    def linked(out: Path) -> worker.ExecResult:
        (out / "assembly.step").symlink_to(elsewhere)
        return worker.ExecResult(ok=True)

    stood_in.worker.whole = linked

    kit = stood_in(_plan(WHOLE_MOST_PARTS + 1))

    assert kit.said["assembly_step"] is False
    assert "Its whole STEP could not be written (the worker left none)" in kit.said["note"]
    assert not (kit.directory / "assembly.step").exists()
    assert not (kit.directory / "assembly.step").is_symlink()


def test_a_kit_whose_budget_is_spent_before_its_whole_step_is_kept_without_it(stood_in, tmp_path):
    # Every leaf is built and every other file written by then: refused there,
    # the kit was lost for a file it can do without, and was said to be too large.
    def clock() -> float:
        return 101.0 if any(tmp_path.glob("kit-*/assembly.glb")) else 0.0

    kit = stood_in(_plan(WHOLE_MOST_PARTS + 1), clock=clock, import_kit_budget_secs=100.0)

    assert kit.said["assembly_step"] is False
    assert len(kit.parts) == WHOLE_MOST_PARTS + 1
    assert (
        "The 100 s an import is given to rebuild a kit (CADLESS_IMPORT_KIT_BUDGET_SECS) were "
        "spent before its whole STEP was written, so no STEP of the whole is kept; each "
        "solid's STEP is."
    ) in kit.said["note"]
    assert not any("whole" in asked for asked in stood_in.worker.asked)


_NO_ROUTE = "the worker is of a release that cannot do this: HTTP Error 404: Not Found"


@pytest.mark.parametrize(
    ("answer", "transient", "why"),
    [
        (
            worker.ExecResult(ok=False, unavailable=True, busy=True, error="busy"),
            True,
            "could not be written now: the build worker was busy with other builds",
        ),
        (
            worker.ExecResult(ok=False, unavailable=True, error="worker unreachable"),
            False,
            "could not be written: the build worker gave no result",
        ),
        (
            # Named as the release it is, and not as one that cannot build a
            # kit leaf by leaf: it has just built this one's leaves.
            worker.ExecResult(ok=False, unavailable=True, error=_NO_ROUTE),
            False,
            "could not be written: the build worker runs an earlier release than this API, "
            "one without the route a kit's whole STEP is written by: update the worker and "
            "the API together",
        ),
    ],
    ids=["busy", "away", "an earlier release"],
)
def test_a_whole_step_no_worker_took_stops_the_import_as_any_request_of_it_does(
    stood_in, answer, transient, why
):
    # Its leaves are kept, so sending the package again goes on from the whole:
    # answered as imported, the kit would be without the file for good.
    stood_in.worker.whole = answer

    with pytest.raises(RebuildUnavailable) as stopped:
        stood_in(_plan(WHOLE_MOST_PARTS + 1))

    assert stopped.value.transient is transient
    assert str(stopped.value) == f"the kit's whole STEP {why}"


def test_a_whole_that_did_not_finish_is_said_so_not_said_to_be_too_many_parts(
    stood_in, monkeypatch
):
    plan = _plan(2)
    real = stood_in.worker.run_items

    def unfinished(build, **given):
        if given["kinds"] == ("step",):
            return worker.ExecResult(ok=False, error="killed")
        return real(build, **given)

    monkeypatch.setattr(leafwise, "run_items", unfinished)

    kit = stood_in(plan)

    # Not measured; its STEP is then written of the stored solids all the same.
    assert kit.said["assembly_step"] is True
    assert (
        "The process putting its whole together did not finish, so no measured motion is kept"
    ) in kit.said["note"]
    assert "more than" not in kit.said["note"]


# --- the whole put together from the solids' meshes ----------------------------------------


def _solid_files(tmp_path, count: int, triangles: int = 1) -> list[Path]:
    files = []
    for n in range(count):
        files.append(tmp_path / f"solid_{n}.glb")
        files[-1].write_bytes(_mesh(triangles))
    return files


def _placing(solid: int, color=None) -> dict:
    return {**leafwise._part(solid, leafwise._UNTURNED), "color": color}


def test_a_whole_of_solids_is_written_and_read_back(tmp_path):
    files = _solid_files(tmp_path, 2)

    size = scene_mesh.write_instanced(
        tmp_path / "whole.glb", files, [_placing(0), _placing(1), _placing(1)], most_bytes=1 << 20
    )

    data = (tmp_path / "whole.glb").read_bytes()
    assert len(data) == size
    assert len(mesh_files.glb_mesh(data, most_triangles=100)[0]) == 9


def test_a_whole_whose_solids_mesh_data_is_past_its_size_is_refused_before_any_is_read(
    tmp_path, monkeypatch
):
    files = _solid_files(tmp_path, 3, triangles=400)
    # Read no further than each file's headers: the document of a whole that
    # cannot be written is never put together.
    monkeypatch.setattr(scene_mesh, "_chunks", lambda *a, **k: pytest.fail("a solid was read"))

    with pytest.raises(scene_mesh.InstancedTooLarge) as refused:
        scene_mesh.write_instanced(
            tmp_path / "whole.glb", files, [_placing(n) for n in range(3)], most_bytes=10_000
        )

    assert "bytes or more, past 10000" in str(refused.value)
    assert not (tmp_path / "whole.glb").exists()


def test_a_whole_of_more_coloured_parts_than_its_size_holds_is_refused_before_one_is_made(
    tmp_path, monkeypatch
):
    files = _solid_files(tmp_path, 1)
    red = [1.0, 0.0, 0.0, 1.0]
    monkeypatch.setattr(scene_mesh, "column_major", lambda m: pytest.fail("a part was placed"))

    with pytest.raises(scene_mesh.InstancedTooLarge):
        scene_mesh.write_instanced(
            tmp_path / "whole.glb", files, [_placing(0, red)] * 2000, most_bytes=100_000
        )

    assert not (tmp_path / "whole.glb").exists()


def test_the_least_a_part_adds_to_a_whole_is_no_more_than_it_does(tmp_path):
    # The bound refuses before the document is made, so it must never be past
    # what the document comes to: a whole just within its size is written.
    files = _solid_files(tmp_path, 1)
    red = [1.0, 0.0, 0.0, 1.0]
    parts = [{**_placing(0, red), "name": ""}] * 50
    size = scene_mesh.write_instanced(tmp_path / "a.glb", files, parts, most_bytes=1 << 20)

    assert scene_mesh.write_instanced(tmp_path / "b.glb", files, parts, most_bytes=size) == size


def test_the_least_a_coloured_part_adds_holds_for_primitives_that_name_nothing(tmp_path):
    # The shortest primitive a file can hold names no attribute: twenty of them
    # in one mesh, drawn by coloured parts, in a whole just within its size.
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {}}] * 20}],
        "buffers": [{"byteLength": 4}],
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    solid = tmp_path / "bare.glb"
    solid.write_bytes(
        scene_mesh._GLB_HEADER.pack(b"glTF", 2, 12 + 8 + len(text) + 8 + 4)
        + scene_mesh._CHUNK.pack(len(text), scene_mesh._JSON)
        + text
        + scene_mesh._CHUNK.pack(4, scene_mesh._BIN)
        + bytes(4)
    )
    parts = [{**_placing(0, [1.0, 0.0, 0.0, 1.0]), "name": ""}] * 50
    size = scene_mesh.write_instanced(tmp_path / "a.glb", [solid], parts, most_bytes=1 << 20)

    assert scene_mesh.write_instanced(tmp_path / "b.glb", [solid], parts, most_bytes=size) == size
