"""A schema-1 item inside a tree: read as a solid item, placed, keyed and built by the closure."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest

from cadless.catalog.item import ItemV2, item_from_document
from cadless.catalog.opaque import opaque_document, opaque_item
from cadless.catalog.rebuild import MOST_CODE_BYTES, MOST_SCRIPT_BYTES
from cadless.catalog.tree import _parts_of, closure_of
from cadless.closure import ClosureRefused, resolve
from cadless.item_key import canonical_pose, item_key
from cadless.solid_store import SolidStore
from tests import test_closure as closure_tests
from tests.item_fixtures import IDENTITY, assembly, leaf, member
from tests.measuring import measures
from tests.test_closure import _build, _key_of

# The loopback worker and the store, as the closure's own tests serve them.
data = closure_tests.data
store = closure_tests.store
unreaped = closure_tests.unreaped
worker_up = closure_tests.worker_up

#: The last step of a schema-1 item: a plate as wide as its one param.
PLATE = "from build123d import Box\n\nparams = {'w': 4.0, 'holes': 2}\n\nresult = Box(params['w'], 2, 1)\n"
#: An earlier step, which an item placed in a tree never runs.
SKETCH = "from build123d import Box\n\nparams = {'w': 1.0}\n\nresult = Box(1, 1, 1)\n"

MOVED = [10, 0, 0, 0, 0, 0, 1]


def _schema_1(
    directory: Path,
    *,
    last: str = PLATE,
    domain: str = "mechanical",
    bodies: int | None = None,
    bbox: list[float] | None = None,
) -> Path:
    """A schema-1 item of two steps in ``directory``, the way the catalog writes one."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "step1.py").write_text(SKETCH)
    (directory / "step2.py").write_text(last)
    final = {"index": 2, "instruction": "Make the plate", "code": "step2.py"}
    if bodies is not None:
        final["expected_bodies"] = bodies
    if bbox is not None:
        final["geometry"] = {"bbox": bbox}
    manifest = {
        "id": "plate",
        "name": "Plate",
        "domain": domain,
        "steps": [{"index": 1, "instruction": "Start", "code": "step1.py"}, final],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


# --- read as a solid item ---------------------------------------------------------


def test_a_schema_1_item_reads_as_a_solid_item_built_by_its_last_script(tmp_path):
    item = opaque_item(_schema_1(tmp_path / "plate", bbox=[4.0, 2.0, 1.0]))

    assert isinstance(item, ItemV2)
    assert (item.id, item.name, item.domain, item.units) == ("plate", "Plate", "mechanical", "mm")
    assert item.body.kind == "solid"
    assert item.body.recipe == PLATE
    assert {name: (p.type, p.value) for name, p in item.params.items()} == {
        "w": ("float", 4.0),
        "holes": ("int", 2),
    }
    assert item.interface.envelope == [4.0, 2.0, 1.0]


def test_its_key_is_the_item_key_of_its_document_and_not_moved_by_its_record_of_baked_files(
    tmp_path,
):
    directory = _schema_1(tmp_path / "plate")
    document = opaque_document(directory)
    before = opaque_item(directory).key

    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["steps"][1]["artifacts"] = {"stl": "step2.stl"}
    (directory / "manifest.json").write_text(json.dumps(manifest))
    (directory / "source.json").write_text('{"by": "someone"}')

    assert before == item_key(document)
    assert item_from_document(document).key == before
    assert opaque_item(directory).key == before


def test_its_key_moves_with_its_last_script(tmp_path):
    first = opaque_item(_schema_1(tmp_path / "a")).key
    wider = opaque_item(_schema_1(tmp_path / "b", last=PLATE.replace("4.0", "5.0"))).key
    assert first != wider


@pytest.mark.parametrize(
    ("made", "said"),
    [
        ({"bodies": 2}, "2 bodies"),
        ({"domain": "house"}, "authored in 'm'"),
        ({"last": PLATE.replace("'holes': 2", "'holes': [1, 2]")}, "['holes']"),
        ({"last": PLATE + "huge = 1" + "0" * 700 + "\n"}, "cannot be placed"),
    ],
    ids=["several bodies", "metres", "a list param", "a script an item cannot hold"],
)
def test_an_item_that_cannot_be_one_solid_in_millimetres_is_refused_saying_why(
    tmp_path, made, said
):
    with pytest.raises(ValueError, match=r"'plate'") as refused:
        opaque_item(_schema_1(tmp_path / "plate", **made))
    assert said in str(refused.value)


def test_a_last_script_longer_than_an_items_code_may_be_is_refused_unread(tmp_path, monkeypatch):
    monkeypatch.setattr("cadless.catalog.opaque.MOST_SCRIPT_BYTES", len(PLATE) - 1)
    with pytest.raises(ValueError, match="longer than"):
        opaque_item(_schema_1(tmp_path / "plate"))


def test_a_last_script_as_long_as_an_items_code_may_be_is_read(tmp_path, monkeypatch):
    monkeypatch.setattr("cadless.catalog.opaque.MOST_SCRIPT_BYTES", len(PLATE.encode()))
    assert opaque_item(_schema_1(tmp_path / "plate")).body.recipe == PLATE


def test_a_last_script_past_a_recipes_cap_is_read_up_to_a_kits_script_ceiling(tmp_path):
    # A kit's opening is one step of up to the script ceiling: where its tree
    # is not kept, its ladder's node reads that step as its last script.
    long = PLATE + "note = '" + "a" * MOST_CODE_BYTES + "'\n"
    assert MOST_CODE_BYTES < len(long) <= MOST_SCRIPT_BYTES
    assert opaque_item(_schema_1(tmp_path / "plate", last=long)).body.recipe == long


def test_a_last_script_that_is_not_utf_8_is_refused(tmp_path):
    directory = _schema_1(tmp_path / "plate")
    (directory / "step2.py").write_bytes(PLATE.encode() + b"# \xff\n")
    with pytest.raises(ValueError, match="not UTF-8 text"):
        opaque_item(directory)


def test_a_last_script_the_key_library_refuses_is_refused_saying_so(tmp_path):
    directory = _schema_1(tmp_path / "plate", last=PLATE.replace("'holes': 2", "'holes': 1e999"))
    with pytest.raises(ValueError, match="'plate' cannot be keyed: inf"):
        opaque_document(directory)


def test_a_last_script_that_is_no_plain_file_is_refused_naming_no_path(tmp_path):
    directory = _schema_1(tmp_path / "plate")
    (directory / "step2.py").unlink()
    (directory / "step2.py").mkdir()
    with pytest.raises(ValueError, match="cannot be read") as refused:
        opaque_item(directory)
    assert str(tmp_path) not in str(refused.value)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_last_script_that_is_a_pipe_is_refused_without_waiting(tmp_path):
    directory = _schema_1(tmp_path / "plate")
    (directory / "step2.py").unlink()
    os.mkfifo(directory / "step2.py")
    raised: list[BaseException] = []

    def read() -> None:
        try:
            opaque_item(directory)
        except BaseException as exc:  # handed back to the test's own thread
            raised.append(exc)

    # In a thread of its own, so a read that waits on the pipe fails this test
    # rather than hanging the run.
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    reader.join(timeout=10)
    assert not reader.is_alive(), "the read waited on the pipe"
    assert len(raised) == 1 and isinstance(raised[0], ValueError)
    assert "not a plain file" in str(raised[0])


def test_a_schema_2_item_is_read_as_itself_and_not_as_an_opaque_one(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(leaf()))
    with pytest.raises(ValueError, match="already a schema-2 item"):
        opaque_item(tmp_path)


# --- placed in a tree, through the closure ----------------------------------------


#: A schema-2 leaf whose literal writes an int and whose item declares a float of
#: another value: the leaf is built with the declared value, as declared.
PEG = "from build123d import Box\n\nparams = {'w': 10}\n\nresult = Box(params['w'], 1, 1)\n"


def _tree(tmp_path):
    """A kit placing the schema-1 plate twice, a schema-2 peg in a pattern of two,
    and the peg twice more, each with params of its own."""
    plate = opaque_document(_schema_1(tmp_path / "plate"))
    peg = leaf("peg", recipe=PEG, params={"w": {"type": "float", "value": 6.0}})
    kit = assembly(
        "kit",
        [
            member("left", plate),
            member("right", plate, at=MOVED),
            member("pegs", peg, pattern=[IDENTITY, MOVED]),
            member("wide", peg, params={"w": 20.0}),
            member("wider", peg, params={"w": 30.0}),
        ],
    )
    items = {doc["key"]: item_from_document(doc) for doc in (plate, peg, kit)}
    return items, kit["key"], plate["key"], peg["key"]


def test_a_kit_with_a_schema_1_member_keys_each_distinct_leaf_once_where_it_is_placed(tmp_path):
    items, root, plate, peg = _tree(tmp_path)
    resolved = resolve(closure_of(items, root), root, _key_of)

    names = ["left", "right", "pegs[0]", "pegs[1]", "wide", "wider"]
    assert [part["name"] for part in resolved.parts] == names
    assert [part["solid"] for part in resolved.parts] == [0, 0, 1, 1, 2, 3]
    poses = {i["name"]: i["pose"] for i in resolved.instances}
    assert poses["right"] == poses["pegs[1]"] == list(canonical_pose(MOVED))
    assert poses["left"] == poses["pegs[0]"] == list(canonical_pose(IDENTITY))
    leaves = {leaf.label: leaf for leaf in resolved.leaves}
    assert leaves[plate].params == {"w": 4.0, "holes": 2}
    assert (leaves[peg].params, leaves[peg].types) == ({"w": 6.0}, {"w": "float"})
    assert type(leaves[peg].params["w"]) is float
    placed = sorted(
        leaf.params["w"] for label, leaf in leaves.items() if label.startswith(peg + "+")
    )
    assert placed == [20.0, 30.0]


def test_a_solid_item_is_a_tree_of_its_own(tmp_path):
    plate = item_from_document(opaque_document(_schema_1(tmp_path / "plate")))
    resolved = resolve(closure_of({plate.key: plate}, plate.key), plate.key, _key_of)
    assert [part["name"] for part in resolved.parts] == [plate.key]
    assert resolved.leaves[0].params == {"w": 4.0, "holes": 2}


def test_a_member_the_tree_does_not_hold_is_refused(tmp_path):
    items, root, plate, _ = _tree(tmp_path)
    del items[plate]
    with pytest.raises(ClosureRefused, match="not in the tree"):
        closure_of(items, root)


def test_an_item_held_under_another_key_than_its_own_is_refused(tmp_path):
    items, root, plate, peg = _tree(tmp_path)
    items[plate] = items[peg]
    with pytest.raises(ClosureRefused, match="not its key"):
        closure_of(items, root)


def test_a_tree_building_more_than_a_build_may_have_is_refused_each_pattern_copy_counted(
    tmp_path, monkeypatch
):
    # Six parts, two of them one pattern's copies: one part over the cap only
    # with both copies counted.
    monkeypatch.setattr("cadless.catalog.tree.MAX_PARTS", 5)
    items, root, _, _ = _tree(tmp_path)
    with pytest.raises(ClosureRefused, match="more than 5 parts"):
        closure_of(items, root)


def _kit_of_groups(groups: int, *, then: int = 0, pattern: int | None = None):
    """A kit placing ``groups`` distinct groups of two leaves each, then ``then``
    distinct leaves of its own; with ``pattern``, the first group alone, that many
    times over."""
    documents, placed = [], []
    for g in range(groups):
        left, right = (
            leaf(f"l{g}", params={"w": {"type": "float", "value": float(g + 1)}}),
            leaf(f"r{g}", params={"w": {"type": "float", "value": float(g + 100)}}),
        )
        group = assembly(f"g{g}", [member("a", left), member("b", right, at=MOVED)])
        documents += [left, right, group]
        placed.append(member(f"g{g}", group))
    for n in range(then):
        own = leaf(f"own{n}", params={"w": {"type": "float", "value": float(n + 200)}})
        documents.append(own)
        placed.append(member(f"own{n}", own))
    if pattern is not None:
        placed = [member("g", documents[2], pattern=[IDENTITY] * pattern)]
        documents = documents[:3]
    kit = assembly("kit", placed)
    items = {d["key"]: item_from_document(d) for d in (*documents, kit)}
    return items, kit["key"]


@pytest.fixture
def six_parts(monkeypatch):
    """A build of at most six parts, for the tree's count and the closure's alike."""
    monkeypatch.setattr("cadless.catalog.tree.MAX_PARTS", 6)
    monkeypatch.setattr("cadless.closure.MAX_PARTS", 6)


def test_a_tree_of_groups_is_held_to_its_parts_and_not_to_its_placements(six_parts):
    # Nine placements, six parts: within the bound the closure holds it to.
    items, root = _kit_of_groups(3)
    resolved = resolve(closure_of(items, root), root, _key_of)
    assert len(resolved.parts) == 6

    items, root = _kit_of_groups(3, then=1)
    with pytest.raises(ClosureRefused, match="more than 6 parts"):
        closure_of(items, root)


def test_a_group_placed_many_times_is_counted_as_many_times(six_parts):
    # One group of two leaves, in a pattern of four: eight parts in three placements.
    items, root = _kit_of_groups(1, pattern=4)
    with pytest.raises(ClosureRefused, match="more than 6 parts"):
        closure_of(items, root)


def test_a_sub_assembly_placed_under_two_parents_is_counted_under_each_and_not_taken_for_a_cycle():
    # R places A and B, and both place C, which holds two pegs: C is walked twice,
    # once under each parent, and is no cycle either time.
    c = assembly("c", [member("p", leaf("peg"), pattern=[IDENTITY, MOVED])])
    a, b = assembly("a", [member("c", c)]), assembly("b", [member("c", c)])
    r = assembly("r", [member("a", a), member("b", b)])
    items = {d["key"]: item_from_document(d) for d in (leaf("peg"), c, a, b, r)}

    resolved = resolve(closure_of(items, r["key"]), r["key"], _key_of)

    assert _parts_of(items, r["key"]) == len(resolved.parts) == 4


def test_an_item_reached_from_itself_is_refused_where_keys_were_forged():
    # No item read through item_from_document can reach itself, since its key
    # covers the keys it places; a mapping of items built without that check can.
    def forged(own: str, places: str) -> ItemV2:
        document = assembly(own, [member(places, {"id": places, "key": places * 64})])
        return ItemV2.model_validate({**document, "key": own * 64})

    items = {"a" * 64: forged("a", "b"), "b" * 64: forged("b", "a")}
    with pytest.raises(ClosureRefused, match="'b' places 'a', which already holds it"):
        closure_of(items, "a" * 64)


def test_a_root_the_tree_does_not_hold_is_refused(tmp_path):
    items, _, _, _ = _tree(tmp_path)
    with pytest.raises(ClosureRefused, match="is no item of the tree"):
        closure_of(items, "0" * 64)


@pytest.mark.parametrize(
    "params", [{"nope": 1.0}, {"w": "wide"}], ids=["undeclared", "of another type"]
)
def test_a_member_placed_with_params_its_item_does_not_take_is_refused(params):
    peg = leaf("peg", recipe=PEG, params={"w": {"type": "float", "value": 6.0}})
    kit = assembly("kit", [member("p", peg, params=params)])
    items = {d["key"]: item_from_document(d) for d in (peg, kit)}
    with pytest.raises(ClosureRefused, match="params it does not take"):
        closure_of(items, kit["key"])


def test_a_members_item_placed_with_params_is_refused(tmp_path):
    inner = assembly("inner", [member("p", leaf("peg"))])
    inner["params"] = {"n": {"type": "int", "value": 1}}
    inner = {k: v for k, v in inner.items() if k != "key"}
    inner["key"] = item_key(inner)
    outer = assembly("outer", [member("i", inner, params={"n": 2})])
    items = {d["key"]: item_from_document(d) for d in (leaf("peg"), inner, outer)}
    with pytest.raises(ClosureRefused, match="members item"):
        closure_of(items, outer["key"])


@measures
def test_a_kit_with_a_schema_1_member_builds_through_the_closure_and_stores_each_leaf(
    worker_up, store, tmp_path
):
    items, root, plate, _ = _tree(tmp_path)

    built = _build(closure_of(items, root), worker_up, store, tmp_path, root=root)

    assert built.ok, built.error
    assert [i["name"] for i in built.instances] == [
        "left",
        "right",
        "pegs[0]",
        "pegs[1]",
        "wide",
        "wider",
    ]
    assert len(built.solids) == 4
    assert all(solid["error"] is None for solid in built.solids)
    solids = SolidStore.for_settings(worker_up)
    assert all(solids.entry(solid["key"]) is not None for solid in built.solids)
    plate_volume = next(
        s["volume"] for s in built.solids if s["key"] == built.instances[0]["solid"]
    )
    assert plate_volume == pytest.approx(4.0 * 2 * 1)
