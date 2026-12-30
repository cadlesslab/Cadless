"""A kit rebuilt leaf by leaf leaves what a run of its script leaves.

An import does not run a kit's script: it builds the kit's leaves, each in a
process of its own (:mod:`cadless.catalog.leafwise`). What vouches that the two
are one build is here: for each shape of kit, the script is run once and the
leaves are built, and the two are held to the same solids, each part in the
same place, and the same measurements.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from cadless import exporters, mesh_files, pipeline, reaper, scene_mesh, worker
from cadless.catalog import leafwise
from cadless.catalog.flatten import flatten
from cadless.catalog.item import item_from_document
from cadless.catalog.leafwise import (
    KIT_BUDGET_SECS,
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
    RebuildRefused,
    RebuildUnavailable,
)
from cadless.closure import ResolvedLeaf
from cadless.config import Settings
from cadless.solid_store import SolidStore
from cadless.store import Store
from tests.item_fixtures import assembly, leaf, member
from tests.kit_fixtures import kit_documents
from tests.live_server import LiveServer
from tests.measuring import measures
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

    def both(items, root, progress=None):
        out = tmp_path / f"script-{next(made)}"
        out.mkdir()
        # As an import's one step runs it: built, measured and its motion written.
        script = pipeline.rebuild(
            flatten(items, root).code,
            export_dir=str(out),
            describe=False,
            config=Settings(worker_url="", exec_timeout_secs=120),
            export_scale=1.0,
        ).result
        kit = tmp_path / f"kit-{next(made)}"
        kit.mkdir()
        plan = plan_of(items, root, solids, 1.0)
        leaves = asyncio.run(
            rebuild_kit(plan, kit, store=store, solids=solids, settings=cfg, progress=progress)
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


def _held_to_the_script(script, leaves) -> None:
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
        np.testing.assert_allclose(ours[0], theirs[0], atol=1e-4)
        np.testing.assert_allclose(ours[1], theirs[1], atol=1e-4)
    assert kit.volume == pytest.approx(ran.volume, rel=1e-9)
    assert kit.bbox == pytest.approx(ran.bbox, abs=1e-6)
    # The whole, put together from the solids' meshes, draws what the kernel's
    # whole draws: the same box, a node for each part under its name, in order.
    ours, theirs = ((d / "assembly.glb").read_bytes() for d in (kit_dir, script_dir))
    for mine, its in zip(_points_drawn(ours), _points_drawn(theirs), strict=True):
        np.testing.assert_allclose(mine, its, atol=1e-4)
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
def test_a_kit_past_what_one_process_puts_together_is_measured_part_by_part(built, monkeypatch):
    # The same kit, held to be too many parts for one process: no whole STEP, and
    # the whole's box from each part's, the turned ones each measured turned.
    monkeypatch.setattr(leafwise, "WHOLE_MOST_PARTS", 3)
    items, root = nested_kit()

    script, (kit, kit_dir) = built(items, root)

    _held_to_the_script(script, (kit, kit_dir))
    assert kit.said["assembly_step"] is False
    assert "no STEP of the whole" in kit.said["note"]
    assert not (kit_dir / "assembly.step").exists()
    assert not (kit_dir / "assembly.json").exists()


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


def test_the_budgets_an_import_rebuilds_a_kit_under():
    # policy lock. A kit's budget is hours, where a step's is minutes: the
    # larger measured kit takes three hours from an empty store, and the
    # budget is twice that. Lower, that kit is refused on its first import;
    # higher, one sender holds a worker's turns for longer.
    assert KIT_BUDGET_SECS == 6 * 3600
    assert KIT_BUDGET_SECS > IMPORT_BUDGET_SECS
    # policy lock. The whole is put together in one process only for as many
    # parts as a step kept in part files may have: that process writes a file
    # of each part. Higher, every import of a large kit starts a process it
    # cannot finish.
    assert WHOLE_MOST_PARTS == MOST_PARTS == 64
    # policy lock. A kit's files are held to a ceiling of their own, eight
    # times what a package may bring: the larger measured kit keeps more than a
    # package's 128 MiB. Lower, that kit is refused once built; higher, one
    # import may leave more than a gibibyte on the data volume.
    assert MOST_KIT_KEPT_BYTES == 1024**3


# --- with no worker: what refuses a kit before, and between, its leaves ------------------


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


def test_a_kit_authored_in_other_units_has_no_plan_its_script_is_run():
    # A leaf's files come from a measurement of one stored solid, which writes
    # them unscaled: planned, a kit in inches would keep solids 25.4 times small.
    items, root = helpers_kit()

    assert plan_of(items, root, solids=None, scale=25.4) is None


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
