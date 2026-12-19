"""A check by levels: each meeting of two solids measured once and kept, and a certificate only ever stricter."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import time

import pytest

from cadless import level_check
from cadless.assembly_measure import measure_assembly
from cadless.item_key import canonical_pose
from cadless.level_check import HERE, Row, check_tree
from cadless.level_measure import KernelMeasurer, location
from cadless.pair_facts import (
    BOX,
    DEPTH,
    EXACT,
    FactRefused,
    FactStore,
    PairFact,
    compose,
    question,
)

build123d = pytest.importorskip("build123d")


def _key(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _solid(x: float, y: float, z: float) -> bytes:
    from cadless.solid_bytes import encode

    return encode(build123d.Solid(build123d.Box(x, y, z).solids()[0].wrapped))


def _at(x: float, y: float, z: float) -> tuple[float, ...]:
    return (float(x), float(y), float(z), *HERE[3:])


BLOCK, PLATE, OTHER_PLATE, HANDLE, SLAB = (
    _key(n) for n in ("block", "plate", "plate2", "handle", "slab")
)
ROW, DECK, ROOT, SECOND_ROOT = (_key(n) for n in ("row", "deck", "root", "root2"))
SOLIDS = {
    BLOCK: _solid(10, 10, 10),
    PLATE: _solid(100, 30, 2),
    OTHER_PLATE: _solid(100, 30, 4),
    HANDLE: _solid(4, 4, 4),
    SLAB: _solid(100, 100, 10),
}
#: Ten blocks touching in a line; three such rows side by side; six decks
#: stacked on a plate, two handles on the top deck: 183 leaves over three levels.
TREE = {
    ROW: [Row(f"block {i}", BLOCK, _at(10 * i, 0, 0)) for i in range(10)],
    DECK: [Row(f"row {j}", ROW, _at(0, 10 * j, 0)) for j in range(3)],
    ROOT: [
        Row("plate", PLATE, _at(45, 10, -6)),
        *(Row(f"deck {k}", DECK, _at(0, 0, 10 * k)) for k in range(6)),
        Row("handle a", HANDLE, _at(0, 0, 57)),
        Row("handle b", HANDLE, _at(90, 20, 57)),
    ],
    SECOND_ROOT: [
        Row("plate", OTHER_PLATE, _at(45, 10, -7)),
        *(Row(f"deck {k}", DECK, _at(0, 0, 10 * k)) for k in range(2)),
    ],
}
#: Three blocks in a line, the last two sharing half of one.
LINE = _key("line")
LINE_TREE = {
    LINE: [
        Row("a", BLOCK, _at(0, 0, 0)),
        Row("b", BLOCK, _at(10, 0, 0)),
        Row("c", BLOCK, _at(15, 0, 0)),
    ]
}


class Counting(KernelMeasurer):
    """The kernel measurer, keeping every pair and level it was asked."""

    def __init__(self, solids) -> None:
        super().__init__(solids)
        self.pairs: list = []
        self.levels: list = []
        self.known: list = []

    def pair(self, a, b, rel):
        self.pairs.append((a, b, tuple(rel)))
        return super().pair(a, b, rel)

    def level(self, names, bodies, known, time_budget, probe_budget):
        self.levels.append(tuple(names))
        self.known.append(dict(known))
        return super().level(names, bodies, known, time_budget, probe_budget)


class First(random.Random):
    """A draw that samples the first facts it is handed, so a test knows which are measured."""

    def sample(self, population, k):
        return list(population)[:k]


def _leaf_count(key: str) -> int:
    return 1 if key not in TREE else sum(_leaf_count(row.child) for row in TREE[key])


def _fact(asked, measured) -> PairFact:
    return PairFact(*asked, shared=measured[0], gap=measured[1], proof=EXACT)


def _line_facts():
    ab, _ = question(BLOCK, _at(0, 0, 0), BLOCK, _at(10, 0, 0))
    bc, _ = question(BLOCK, _at(10, 0, 0), BLOCK, _at(15, 0, 0))
    kernel = KernelMeasurer(SOLIDS)
    return _fact(ab, kernel.pair(*ab)), _fact(bc, kernel.pair(*bc))


# -- the acceptance criteria -----------------------------------------------------


def test_a_nested_kit_of_183_parts_gets_an_order_ruled_within_the_time_budget(tmp_path):
    # A synthetic stand-in for a lab kit of 183 parts: the kit itself is not here.
    assert _leaf_count(ROOT) == 183
    budget = 10.0
    started = time.monotonic()
    found = check_tree(ROOT, TREE, KernelMeasurer(SOLIDS), FactStore(tmp_path), time_budget=budget)
    assert time.monotonic() - started < budget
    assert found.ruled, found.levels
    assert sorted(found.levels[ROOT]["measured"]["order"]) == list(range(len(TREE[ROOT])))


def test_a_second_item_reusing_a_checked_sub_assembly_measures_none_of_its_inner_pairs(tmp_path):
    store = FactStore(tmp_path)
    first = Counting(SOLIDS)
    assert check_tree(ROOT, TREE, first, store).ruled
    assert [q for q in first.pairs if q[0] == BLOCK and q[1] == BLOCK]

    second = Counting(SOLIDS)
    found = check_tree(SECOND_ROOT, TREE, second, store)
    assert found.ruled
    assert second.pairs, "the new plate's meetings are new questions"
    assert not [q for q in second.pairs if q[0] == BLOCK and q[1] == BLOCK]
    # The deck and its rows are levels ruled once: not measured again either.
    assert second.levels == [tuple(row.name for row in TREE[SECOND_ROOT])]
    assert found.levels_reused == 2


def test_a_certificate_with_one_wrong_fact_is_voided_by_the_spot_check():
    measurer = Counting(SOLIDS)
    check_tree(DECK, TREE, measurer, None)
    kernel = KernelMeasurer(SOLIDS)
    facts = [_fact(q, kernel.pair(*q)) for q in measurer.pairs]
    wrong = dataclasses.replace(facts[0], gap=facts[0].gap + 0.5)
    measurer = Counting(SOLIDS)
    found = check_tree(DECK, TREE, measurer, None, certificate=[wrong, *facts[1:]], spot_check=1.0)
    assert found.certificate == {"supplied": len(facts), "taken": 0, "voided": True}
    assert set(measurer.pairs) == {f.question for f in facts}
    assert found.ruled


# -- a certificate is only ever stricter ---------------------------------------------


@pytest.mark.parametrize("seed", range(6))
def test_a_certificate_saying_two_overlapping_parts_are_clear_never_rules_the_order(seed):
    ab, bc = _line_facts()
    assert bc.shared > 0
    clear = dataclasses.replace(bc, shared=0.0, gap=0.0)
    found = check_tree(
        LINE,
        LINE_TREE,
        KernelMeasurer(SOLIDS),
        None,
        certificate=[ab, clear],
        spot_check=0.5,
        _draw=random.Random(seed),
    )
    assert not found.ruled
    assert found.levels[LINE]["measured"]["overlaps"]


def test_a_certificate_saying_two_parts_overlap_is_taken_unmeasured_once_its_sample_agrees():
    ab, bc = _line_facts()
    measurer = Counting(SOLIDS)
    found = check_tree(
        LINE, LINE_TREE, measurer, None, certificate=[ab, bc], spot_check=0.01, _draw=First()
    )
    assert ab.question in measurer.pairs and bc.question not in measurer.pairs
    assert found.certificate == {"supplied": 2, "taken": 1, "voided": False}
    assert found.levels[LINE]["measured"]["overlaps"]


def test_a_certificate_saying_two_parts_are_clear_is_measured_though_its_sample_agrees():
    ab, bc = _line_facts()
    measurer = Counting(SOLIDS)
    found = check_tree(
        LINE, LINE_TREE, measurer, None, certificate=[bc, ab], spot_check=0.01, _draw=First()
    )
    assert ab.question in measurer.pairs and bc.question in measurer.pairs
    assert found.certificate["taken"] == 0


def test_a_certificate_voided_by_its_sample_has_none_of_its_other_facts_taken():
    # One wrong fact drawn voids the whole certificate: the overlap it also
    # says, which the sample did not draw, is measured rather than taken.
    ab, bc = _line_facts()
    wrong = dataclasses.replace(ab, gap=ab.gap + 0.5)
    measurer = Counting(SOLIDS)
    found = check_tree(
        LINE, LINE_TREE, measurer, None, certificate=[wrong, bc], spot_check=0.01, _draw=First()
    )
    assert found.certificate == {"supplied": 2, "taken": 0, "voided": True}
    assert bc.question in measurer.pairs


def test_a_box_fact_in_a_certificate_stands_in_for_nothing():
    apart = _key("apart")
    tree = {apart: [Row("a", BLOCK, _at(0, 0, 0)), Row("b", BLOCK, _at(13, 0, 0))]}
    asked, _ = question(BLOCK, _at(0, 0, 0), BLOCK, _at(13, 0, 0))
    bound = PairFact(*asked, shared=0.0, gap=0.0, proof=BOX)
    found = check_tree(apart, tree, Counting(SOLIDS), None, certificate=[bound], spot_check=1.0)
    assert found.levels[apart]["measured"]["gaps"] == [[0, 1, pytest.approx(3.0)]]
    assert found.certificate == {"supplied": 1, "taken": 0, "voided": False}  # never matched


def test_a_depth_fact_stands_in_for_no_measured_pair():
    ab, bc = _line_facts()
    depth = [PairFact(*f.question, None, None, DEPTH, {"0,0,1": "free"}) for f in (ab, bc)]
    measurer = Counting(SOLIDS)
    found = check_tree(LINE, LINE_TREE, measurer, None, certificate=depth, spot_check=1.0)
    assert found.certificate["taken"] == 0
    assert bc.question in measurer.pairs


def test_a_certificate_fact_is_never_kept(tmp_path):
    ab, bc = _line_facts()
    store = FactStore(tmp_path)
    measurer = KernelMeasurer(SOLIDS)
    check_tree(
        LINE, LINE_TREE, measurer, store, certificate=[ab, bc], spot_check=0.01, _draw=First()
    )
    solids = (measurer.digest(BLOCK), measurer.digest(BLOCK))
    assert store.get(ab.question, *solids) is not None  # measured by the spot check
    assert store.get(bc.question, *solids) is None
    assert not list(tmp_path.rglob("levels/*/*.json"))


def test_a_certificate_is_unused_with_no_spot_check():
    ab, bc = _line_facts()
    measurer = Counting(SOLIDS)
    found = check_tree(LINE, LINE_TREE, measurer, None, certificate=[ab, bc], spot_check=0.0)
    assert found.certificate["taken"] == 0
    assert bc.question in measurer.pairs


# -- what a level hands on and opens -----------------------------------------------


def _flat(tree, root):
    """The leaves under ``root`` placed where the tree puts them, as the flat check takes them."""
    kernel = KernelMeasurer(SOLIDS)

    def walk(key, at):
        if key not in tree:
            return [kernel.solid(key).moved(location(at))]
        return [part for row in tree[key] for part in walk(row.child, compose(at, row.pose))]

    return walk(root, HERE)


def test_each_meeting_is_measured_once_and_a_level_probes_no_pair_it_was_handed():
    measurer = Counting(SOLIDS)
    check_tree(DECK, TREE, measurer, None)
    assert len(measurer.pairs) == len(set(measurer.pairs))
    deck_known = measurer.known[measurer.levels.index(tuple(r.name for r in TREE[DECK]))]
    assert set(deck_known) == {(0, 1), (1, 2)}


def test_overlapping_members_report_the_volume_the_flat_check_measures():
    pair, left = _key("pair"), _key("left")
    # Two blocks of one member overlapping each other, and a third block in both.
    tree = {
        left: [Row("a1", BLOCK, _at(0, 0, 0)), Row("a2", BLOCK, _at(5, 0, 0))],
        pair: [Row("left", left, HERE), Row("right", BLOCK, _at(8, 0, 0))],
    }
    found = check_tree(pair, tree, KernelMeasurer(SOLIDS), None)
    # The right block shares with the space the left member fills: x from 3 to
    # 10 of it, not the two blocks' shares summed (200 + 700).
    assert found.levels[pair]["measured"]["overlaps"] == [[0, 1, pytest.approx(700.0)]]


def test_a_turned_sub_assembly_meets_where_the_flat_check_finds_it():
    turned, top = _key("turned"), _key("top")
    half = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    # A row of ten turned half about z, so it runs along -x (a turn exact on the
    # pose grid), one block of it one millimetre into a block beside it.
    tree = {
        turned: list(TREE[ROW]),
        top: [Row("block", BLOCK, _at(-20, 9, 0)), Row("row", turned, half)],
    }
    measurer = Counting(SOLIDS)
    found = check_tree(top, tree, measurer, None)
    flat_parts = _flat(tree, top)
    flat = measure_assembly(flat_parts)
    flat_shared = sum(shared for a, _b, shared in flat.overlaps if a == 0)
    assert flat_shared == pytest.approx(100.0)
    assert found.levels[top]["measured"]["overlaps"] == [[0, 1, pytest.approx(flat_shared)]]
    # Found by opening the pair, not left for the level to probe whole.
    assert measurer.known[-1][(0, 1)][0] == pytest.approx(flat_shared)


def _slab_tree(k):
    def turn(axis, angle):
        n = math.sqrt(sum(v * v for v in axis))
        return tuple(v / n * math.sin(angle / 2) for v in axis) + (math.cos(angle / 2),)

    tilted = canonical_pose((0, 0, 0, *turn((0.3, 0.5, 0.8), 0.7 + 0.01 * k)))
    on_top = canonical_pose(compose(tilted, (0, 0, 10.0, *turn((0, 0, 1), 0.4 + 0.013 * k))))
    node = _key(f"slabs {k}")
    return node, {node: [Row("under", SLAB, tilted), Row("over", SLAB, on_top)]}


@pytest.mark.parametrize("stored", [False, True])
def test_a_meeting_rounding_could_change_is_measured_where_the_tree_places_it(tmp_path, stored):
    store = FactStore(tmp_path) if stored else None
    for k in range(30):
        node, tree = _slab_tree(k)
        if stored:
            # The question's own answer, at its rounded placement, kept first.
            kernel = KernelMeasurer(SOLIDS)
            under, over = tree[node]
            asked, _ = question(SLAB, under.pose, SLAB, over.pose)
            store.put(_fact(asked, kernel.pair(*asked)), kernel.digest(SLAB), kernel.digest(SLAB))
        found = check_tree(node, tree, KernelMeasurer(SOLIDS), store)
        flat = measure_assembly(_flat(tree, node))
        says = bool(found.levels[node]["measured"]["overlaps"])
        assert says == any(shared > 1e-9 for *_ab, shared in flat.overlaps), k


def test_a_fact_clear_by_less_than_the_tolerance_and_the_drift_is_measured_where_placed(
    tmp_path,
):
    # A stored fact clear of the tolerance by less than rounding can move a
    # point is not the same answer at the placement the tree gives: measured there.
    from cadless.assembly_check import MATING_TOLERANCE_MOST_MM

    store, tried = FactStore(tmp_path), 0
    for k in range(30):
        node, tree = _slab_tree(k)
        if check_tree(node, tree, KernelMeasurer(SOLIDS), None).measured_where_placed == 0:
            continue  # this placement rounds to itself
        kernel = KernelMeasurer(SOLIDS)
        under, over = tree[node]
        asked, _ = question(SLAB, under.pose, SLAB, over.pose)
        near = PairFact(*asked, shared=0.0, gap=MATING_TOLERANCE_MOST_MM + 1e-12, proof=EXACT)
        store.put(near, kernel.digest(SLAB), kernel.digest(SLAB))
        found = check_tree(node, tree, KernelMeasurer(SOLIDS), store)
        assert (found.reused, found.measured_where_placed) == (0, 1), k
        tried += 1
    assert tried


def test_a_fact_clear_by_the_margin_hands_on_the_least_gap_it_can_be_where_placed(tmp_path):
    # Read at the rounded placement, the gap can be up to the drift less where
    # the tree places the two: that least is what the level is handed.
    store, tried = FactStore(tmp_path), 0
    for k in range(30):
        node, tree = _slab_tree(k)
        if check_tree(node, tree, KernelMeasurer(SOLIDS), None).measured_where_placed == 0:
            continue
        kernel = KernelMeasurer(SOLIDS)
        under, over = tree[node]
        asked, _ = question(SLAB, under.pose, SLAB, over.pose)
        store.put(
            PairFact(*asked, shared=0.0, gap=9.0, proof=EXACT),
            kernel.digest(SLAB),
            kernel.digest(SLAB),
        )
        measurer = Counting(SOLIDS)
        check_tree(node, tree, measurer, store)
        _shared, gap, _measured = measurer.known[0][(0, 1)]
        assert 9.0 - 1e-3 < gap < 9.0, k
        tried += 1
    assert tried


def test_a_box_far_from_its_origin_is_placed_on_the_turn_at_unit_length():
    # A turn a few millionths off unit length scales the rows; a box ten metres
    # from its origin then came out a hundredth of a millimetre too small.
    far = _key("far")

    class FarBox(Fake):
        def box(self, leaf):
            return (9990.0, -5.0, -5.0, 10000.0, 5.0, 5.0)

    check = level_check._Check(far, {}, FarBox(), None, 10.0, 10)
    half = math.sqrt(0.5)
    turned = (0.0, 0.0, 0.0, 0.0, 0.0, half * (1 - 2e-6), half * (1 - 2e-6))
    placed = check.placed_box(far, turned)
    # A quarter turn about z carries x to y: the box spans y from 9990 to 10000.
    assert placed[1] <= 9990.0 + 1e-9 and placed[4] >= 10000.0 - 1e-9


# -- the clock and the bounds ---------------------------------------------------------


class Fake:
    """A measurer of unit cubes that answers at once, counting what it is asked."""

    def __init__(self) -> None:
        self.calls = 0

    def box(self, leaf):
        self.calls += 1
        return (-0.5, -0.5, -0.5, 0.5, 0.5, 0.5)

    def digest(self, leaf):
        return leaf

    def pair(self, a, b, rel):
        self.calls += 1
        return (0.0, 0.0)

    def placed(self, a, at_a, b, at_b):
        return self.pair(a, b, at_b)

    def level(self, names, bodies, known, time_budget, probe_budget):
        return {"order": list(range(len(names))), "unchecked": []}


def _chain(depth: int, rows: int = 2):
    tree, child = {}, _key("cube")
    for level in range(depth):
        node = _key(f"chain {level}")
        tree[node] = [Row(f"r{i}", child, _at(i, 0, 0)) for i in range(rows)]
        child = node
    return child, tree


def test_a_deep_doubling_tree_stays_within_the_checks_clock():
    root, tree = _chain(10)
    started = time.monotonic()
    check_tree(root, tree, Fake(), None, time_budget=0.5)
    assert time.monotonic() - started < 1.5


def test_a_tree_of_too_many_parts_is_refused_before_anything_is_measured():
    root, tree = _chain(1, rows=2001)
    measurer = Fake()
    found = check_tree(root, tree, measurer, None)
    assert measurer.calls == 0
    assert not found.ruled and "2001 parts" in found.unchecked[0]


def test_a_tree_too_deep_is_refused_before_anything_is_measured():
    root, tree = _chain(17, rows=1)
    measurer = Fake()
    found = check_tree(root, tree, measurer, None)
    assert measurer.calls == 0
    assert not found.ruled


def test_a_measurer_answer_that_is_no_measure_is_neither_used_nor_kept(tmp_path):
    class Wrong(Fake):
        def pair(self, a, b, rel):
            return (-1.0, 0.0)

    store = FactStore(tmp_path)
    root, tree = _chain(1, rows=2)
    found = check_tree(root, tree, Wrong(), store)
    assert found.measured and not list(tmp_path.rglob("pairs/*/*.json"))


def _three_cubes():
    root, tree = _chain(1, rows=3)
    tree[root] = [Row(f"r{i}", _key(f"cube {i}"), _at(i, 0, 0)) for i in range(3)]
    return root, tree


def test_a_full_store_leaves_the_check_measuring(tmp_path):
    root, tree = _three_cubes()
    found = check_tree(root, tree, Fake(), FactStore(tmp_path, most_records=1))
    assert len(found.measured) == 3
    assert len(list(tmp_path.rglob("*.json"))) == 1


def test_a_check_writes_no_more_than_its_share_of_the_store(tmp_path, monkeypatch):
    monkeypatch.setattr(level_check, "MOST_WRITTEN", 2)
    root, tree = _three_cubes()
    found = check_tree(root, tree, Fake(), FactStore(tmp_path))
    assert len(found.measured) == 3
    assert len(list(tmp_path.rglob("pairs/*/*.json"))) == 2


# -- the fact itself -----------------------------------------------------------


def _a_fact(**changes) -> PairFact:
    fields = {
        "a": BLOCK,
        "b": BLOCK,
        "rel": _at(10, 0, 0),
        "shared": 0.0,
        "gap": 0.0,
        "proof": EXACT,
    }
    return PairFact(**{**fields, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"proof": DEPTH, "shared": None, "gap": None, "sweep": {"1,0,0": "blocked"}},
        {"proof": DEPTH},
        {"proof": "box", "shared": 1.0},
        {"proof": "exact", "gap": None},
        {"rel": (10.0000001, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)},
        {"a": "not a key"},
        {"gap": -1.0},
        {"sweep": {"2,0,0": "free"}},
    ],
)
def test_a_fact_breaking_its_rules_is_refused(changes):
    with pytest.raises(FactRefused):
        _a_fact(**changes)


def test_a_facts_sweep_does_not_follow_the_mapping_it_was_made_from():
    sweep = {"1,0,0": "free"}
    fact = _a_fact(sweep=sweep)
    sweep["1,0,0"] = "blocked"
    assert fact.sweep == {"1,0,0": "free"}


def test_a_depth_fact_is_never_kept(tmp_path):
    depth = _a_fact(proof=DEPTH, shared=None, gap=None, sweep={"1,0,0": "free"})
    with pytest.raises(FactRefused):
        FactStore(tmp_path).put(depth, "s", "s")


def test_a_question_is_the_same_asked_from_either_side():
    a_at, b_at = (5.0, 1.0, 2.0, 0.0, 0.0, 0.382683, 0.92388), _at(-3, 4, 0)
    assert question(PLATE, a_at, BLOCK, b_at)[0] == question(BLOCK, b_at, PLATE, a_at)[0]
    assert question(BLOCK, a_at, BLOCK, b_at)[0] == question(BLOCK, b_at, BLOCK, a_at)[0]


# -- the store -------------------------------------------------------------------


def _record(root):
    return next(root.rglob("*.json"))


def test_a_fact_kept_is_read_back_only_for_the_solids_and_measuring_it_was_kept_for(tmp_path):
    fact = _a_fact()
    FactStore(tmp_path).put(fact, "one", "one")
    assert FactStore(tmp_path).get(fact.question, "one", "one") == fact
    assert FactStore(tmp_path).get(fact.question, "one", "other") is None
    assert FactStore(tmp_path, measuring="0" * 64).get(fact.question, "one", "one") is None


def test_a_record_under_another_questions_name_is_not_believed(tmp_path):
    store = FactStore(tmp_path)
    asked, planted = _a_fact(), _a_fact(rel=_at(20, 0, 0), gap=10.0)
    store.put(planted, "s", "s")
    store.put(asked, "s", "s")
    _record_of(tmp_path, 0.0).write_bytes(_record_of(tmp_path, 10.0).read_bytes())
    assert store.get(asked.question, "s", "s") is None


def _record_of(root, gap):
    return next(p for p in root.rglob("*.json") if json.loads(p.read_text())["gap"] == gap)


def test_a_link_at_a_facts_name_is_neither_read_nor_written_through(tmp_path):
    store, fact = FactStore(tmp_path / "facts"), _a_fact()
    store.put(fact, "s", "s")
    target = _record(tmp_path / "facts")
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_bytes(target.read_bytes())
    target.unlink()
    os.symlink(elsewhere, target)
    assert store.get(fact.question, "s", "s") is None
    store.put(dataclasses.replace(fact, gap=1.0), "s", "s")
    assert json.loads(elsewhere.read_text())["gap"] == 0.0
    assert not target.is_symlink()
    assert store.get(fact.question, "s", "s").gap == 1.0


def test_a_record_past_the_cap_is_not_read(tmp_path):
    store, fact = FactStore(tmp_path), _a_fact()
    store.put(fact, "s", "s")
    path = _record(tmp_path)
    path.write_bytes(path.read_bytes() + b" " * 20_000)
    assert store.get(fact.question, "s", "s") is None


def test_a_level_is_read_back_only_for_the_members_it_was_kept_for(tmp_path):
    store = FactStore(tmp_path)
    members = [["a", BLOCK, list(HERE)]]
    store.put_level(ROW, "content", members, {"order": [0], "unchecked": []})
    assert store.level(ROW, "content", members) == {"order": [0], "unchecked": []}
    assert store.level(ROW, "content", [["b", BLOCK, list(HERE)]]) is None
    assert store.level(ROW, "other content", members) is None


def test_a_full_store_keeps_nothing_more_and_fails_nothing(tmp_path):
    store = FactStore(tmp_path, most_records=1)
    assert store.put(_a_fact(), "s", "s")
    assert not store.put(_a_fact(rel=_at(20, 0, 0)), "s", "s")


def test_a_store_that_cannot_be_written_or_read_is_a_miss(tmp_path):
    root = tmp_path / "facts"
    root.write_text("not a directory")
    store = FactStore(root)
    assert not store.put(_a_fact(), "s", "s")
    assert store.get(_a_fact().question, "s", "s") is None


def test_a_half_written_record_a_crash_left_is_swept(tmp_path):
    store = FactStore(tmp_path)
    store.put(_a_fact(), "s", "s")
    left = _record(tmp_path).parent / ".x.json.0.writing"
    left.write_bytes(b"{")
    os.utime(left, (0, 0))
    FactStore(tmp_path).put(_a_fact(rel=_at(20, 0, 0)), "s", "s")
    assert not left.exists()


# -- the flat measurement, handed what is known ------------------------------------


def _near_cubes():
    cube = build123d.Solid(build123d.Box(10, 10, 10).solids()[0].wrapped)
    return [cube, cube.moved(build123d.Location((10.5, 0, 0)))]


def test_a_known_pair_is_taken_as_measured_rather_than_probed():
    told = measure_assembly(_near_cubes(), known={(0, 1): (3.0, 0.0, True)})
    assert told.overlaps == [[0, 1, 3.0]]
    assert measure_assembly(_near_cubes()).overlaps == []


def test_a_known_bound_within_the_mating_tolerance_is_asked_of_the_kernel():
    told = measure_assembly(_near_cubes(), known={(0, 1): (0.0, 0.0, False)})
    assert told.gaps == [[0, 1, pytest.approx(0.5)]]


# -- the second review ---------------------------------------------------------------


def _turn(axis, angle):
    n = math.sqrt(sum(v * v for v in axis))
    return tuple(v / n * math.sin(angle / 2) for v in axis) + (math.cos(angle / 2),)


@pytest.mark.parametrize("spacing", [1.0, 0.0, 20.0])
def test_a_wide_flat_node_stays_within_the_checks_clock(spacing):
    root = _key(f"wide {spacing}")
    leaf = _key("cube")
    tree = {root: [Row(f"p{i}", leaf, _at(spacing * i, 0, 0)) for i in range(2000)]}
    started = time.monotonic()
    found = check_tree(root, tree, Fake(), None, time_budget=0.5)
    assert time.monotonic() - started < 1.5
    assert not found.ruled


def test_turned_sub_assemblies_meet_where_the_flat_check_finds_them():
    s1, s2 = _key("sub one"), _key("sub two")
    for k in range(12):
        node, _ = _slab_tree(k)
        tilted = canonical_pose((0, 0, 0, *_turn((0.3, 0.5, 0.8), 0.7 + 0.01 * k)))
        on_top = canonical_pose(compose(tilted, (0, 0, 10.0, *_turn((0, 0, 1), 0.4 + 0.013 * k))))
        tree = {
            s1: [Row("a", SLAB, HERE)],
            s2: [Row("b", SLAB, HERE)],
            node: [Row("s1", s1, tilted), Row("s2", s2, on_top)],
        }
        found = check_tree(node, tree, KernelMeasurer(SOLIDS), None)
        flat = measure_assembly(_flat(tree, node))
        says = bool(found.levels[node]["measured"]["overlaps"])
        assert says == any(shared > 1e-9 for *_ab, shared in flat.overlaps), k


def test_blades_turned_about_one_origin_meet_where_the_flat_check_finds_them():
    from cadless.solid_bytes import encode

    for k in range(1, 25):
        angle = 0.2 + 0.0173 * k
        blade, hub = _key(f"blade {k}"), _key(f"hub {k}")
        wedge = build123d.Polygon(
            (0, 0), (100, 0), (100 * math.cos(angle), 100 * math.sin(angle)), align=None
        )
        solids = {blade: encode(build123d.Solid(build123d.extrude(wedge, 10).solids()[0].wrapped))}
        rows = [
            Row(f"w{m}", blade, canonical_pose((0, 0, 0, *_turn((0, 0, 1), angle * m))))
            for m in (1, 2)
        ]
        tree = {hub: rows}
        found = check_tree(hub, tree, KernelMeasurer(solids), None)
        kernel = KernelMeasurer(solids)
        flat = measure_assembly([kernel.solid(blade).moved(location(r.pose)) for r in rows])
        says = bool(found.levels[hub]["measured"]["overlaps"])
        assert says == any(shared > 1e-9 for *_ab, shared in flat.overlaps), k


def test_a_level_is_not_reused_once_a_solid_under_it_is_replaced(tmp_path):
    store = FactStore(tmp_path)
    assert check_tree(ROW, TREE, Counting(SOLIDS), store).ruled
    replaced = Counting({**SOLIDS, BLOCK: _solid(10, 10, 9.999)})
    found = check_tree(ROW, TREE, replaced, store)
    assert found.levels_reused == 0
    assert replaced.levels and replaced.pairs


def test_a_fuse_that_loses_a_solid_leaves_the_compound(monkeypatch):
    from cadless import level_measure

    kernel = KernelMeasurer(SOLIDS)
    solids = [kernel.solid(BLOCK).moved(location(_at(10 * i, 0, 0))) for i in range(3)]
    monkeypatch.setattr(type(solids[0]), "fuse", lambda self, *others: self)
    body = level_measure._fused(solids, time.monotonic() + 10)
    assert len(body.solids()) == 3


def test_a_fuse_that_loses_a_solid_inside_the_others_box_leaves_the_compound(monkeypatch):
    # A cage of four walls, a floor inside their height and a lid, with a block
    # shut inside. A fuse that silently drops the floor keeps the cage's box, and
    # the block would leave through the missing floor: the volume tells.
    wall_x, wall_y, floor, lid, small = (_key(n) for n in ("wx", "wy", "floor", "lid", "small"))
    cage, boxed = _key("cage"), _key("boxed")
    solids = {
        wall_x: _solid(2, 24, 20),
        wall_y: _solid(20, 2, 20),
        floor: _solid(20, 20, 3),
        lid: _solid(24, 24, 2),
        small: _solid(6, 6, 6),
    }
    tree = {
        cage: [
            Row("left", wall_x, _at(-11, 0, 0)),
            Row("right", wall_x, _at(11, 0, 0)),
            Row("front", wall_y, _at(0, -11, 0)),
            Row("back", wall_y, _at(0, 11, 0)),
            Row("lid", lid, _at(0, 0, 11)),
            Row("floor", floor, _at(0, 0, -8.5)),
        ],
        boxed: [Row("cage", cage, HERE), Row("block", small, HERE)],
    }
    real = build123d.Solid.fuse

    def dropping_the_floor(self, *others):
        return real(self, *[o for o in others if o.bounding_box().max.Z > -5])

    monkeypatch.setattr(build123d.Solid, "fuse", dropping_the_floor)

    found = check_tree(boxed, tree, KernelMeasurer(solids), None)

    measured = found.levels[boxed]["measured"]
    assert measured["order"] is None
    assert measured["trapped"]


def test_a_store_drops_what_another_measuring_kept_once_it_lies_untouched(tmp_path):
    FactStore(tmp_path, measuring="a" * 64).put(_a_fact(), "s", "s")
    FactStore(tmp_path, measuring="c" * 64).put(_a_fact(), "s", "s")
    two_days = time.time() - 2 * 24 * 3600
    os.utime(tmp_path / "v1" / ("a" * 16), (two_days, two_days))
    FactStore(tmp_path, measuring="b" * 64).put(_a_fact(), "s", "s")
    assert not (tmp_path / "v1" / ("a" * 16)).exists()
    # Another build writing now shares the directory: its records stay.
    assert (tmp_path / "v1" / ("c" * 16)).exists()


def test_facts_leave_room_for_levels(tmp_path):
    store = FactStore(tmp_path, most_bytes=3 * 4096)
    assert store.put(_a_fact(), "s", "s")
    assert store.put(_a_fact(rel=_at(20, 0, 0)), "s", "s")
    assert not store.put(_a_fact(rel=_at(30, 0, 0)), "s", "s")
    assert store.put_level(ROW, "c", [["a", BLOCK, list(HERE)]], {"order": [0], "unchecked": []})


def test_a_store_it_cannot_count_writes_nothing_more(tmp_path):
    (tmp_path / "v1").mkdir()
    (tmp_path / "v1").chmod(0)
    try:
        store = FactStore(tmp_path)
        assert not store.put(_a_fact(), "s", "s")
    finally:
        (tmp_path / "v1").chmod(0o755)
    assert not store.put(_a_fact(), "s", "s")


def test_a_store_drops_another_measurings_records_where_unlinking_a_directory_is_refused(
    tmp_path, monkeypatch
):
    # macOS refuses to unlink a directory with EPERM where Linux says EISDIR:
    # told apart by that error, the old records were never removed there.
    import errno
    import stat as stat_module

    from cadless import pair_facts

    FactStore(tmp_path, measuring="a" * 64).put(_a_fact(), "s", "s")
    two_days = time.time() - 2 * 24 * 3600
    os.utime(tmp_path / "v1" / ("a" * 16), (two_days, two_days))
    real = os.unlink

    def as_macos(name, *, dir_fd=None):
        found = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        if stat_module.S_ISDIR(found.st_mode):
            raise PermissionError(errno.EPERM, "Operation not permitted", name)
        return real(name, dir_fd=dir_fd)

    monkeypatch.setattr(pair_facts.os, "unlink", as_macos)
    FactStore(tmp_path, measuring="b" * 64)
    assert not (tmp_path / "v1" / ("a" * 16)).exists()


def test_a_store_clears_another_measurings_records_when_built_not_in_a_check(tmp_path):
    # The upkeep runs once, as the store is built; the check that writes later
    # spends nothing of its clock on it.
    FactStore(tmp_path, measuring="a" * 64).put(_a_fact(), "s", "s")
    two_days = time.time() - 2 * 24 * 3600
    os.utime(tmp_path / "v1" / ("a" * 16), (two_days, two_days))
    store = FactStore(tmp_path, measuring="b" * 64)
    assert not (tmp_path / "v1" / ("a" * 16)).exists()

    def counted_again():
        raise AssertionError("counted during a write")

    store._count = counted_again
    assert store.put(_a_fact(), "s", "s")


def test_one_store_a_process_for_one_data_directory(tmp_path):
    from cadless.config import Settings

    config = Settings(data_dir=tmp_path)
    assert FactStore.for_settings(config) is FactStore.for_settings(config)


def test_a_node_placing_nothing_is_refused_in_words():
    empty = _key("empty")
    found = check_tree(empty, {empty: []}, Fake(), None)
    assert found.unchecked == [f"pairs: the node {empty[:12]} places nothing"]


def test_an_overlap_taken_from_a_certificate_touches_whatever_gap_it_wrote():
    ab, bc = _line_facts()
    far = dataclasses.replace(bc, gap=5.0)
    found = check_tree(
        LINE,
        LINE_TREE,
        KernelMeasurer(SOLIDS),
        None,
        certificate=[ab, far],
        spot_check=0.01,
        _draw=First(),
    )
    assert found.certificate["taken"] == 1
    assert [1, 2, 0.0] in found.levels[LINE]["measured"]["gaps"]


def test_the_measuring_digest_follows_every_module_and_the_kernels_version(monkeypatch):
    from cadless import pair_facts

    modules = pair_facts.measuring_modules()
    assert {"cadless.printer_profile", "cadless.solid_bytes", "cadless.assembly_tree"} <= set(
        modules
    )
    before = pair_facts.measuring_digest()
    pair_facts.measuring_digest.cache_clear()
    monkeypatch.setattr(pair_facts.importlib.metadata, "version", lambda name: "0-other")
    try:
        assert pair_facts.measuring_digest() != before
    finally:
        pair_facts.measuring_digest.cache_clear()


def test_a_wide_node_of_parts_mostly_apart_is_ruled_within_the_checks_clock():
    root, leaf = _key("wide line"), _key("cube")
    tree = {root: [Row(f"p{i}", leaf, _at(1.0 * i, 0, 0)) for i in range(1000)]}
    assert check_tree(root, tree, Fake(), None, time_budget=8.0).ruled


def test_a_placement_undone_is_no_placement_though_its_turn_is_off_unit_length():
    from cadless.pair_facts import invert

    placed = (100.0, 200.0, 300.0, 0.0, 0.0, 0.707107, 0.707107)
    back = compose(placed, invert(placed))
    assert max(abs(v) for v in back[:3]) < 1e-9


def test_the_measuring_digest_follows_a_module_the_measuring_modules_import(monkeypatch):
    from cadless import pair_facts

    before = pair_facts.measuring_digest()
    pair_facts.measuring_digest.cache_clear()
    read = pair_facts._source
    monkeypatch.setattr(
        pair_facts,
        "_source",
        lambda name: b"changed" if name == "cadless.printer_profile" else read(name),
    )
    try:
        assert pair_facts.measuring_digest() != before
    finally:
        pair_facts.measuring_digest.cache_clear()


# Keeps facts with build123d and OCP unable to run, as the API, which holds no
# kernel, would, and checks that nothing tried to load the kernel; argv[1] is the
# source tree to import from, argv[2] a directory for the store.
_KEPT_WITHOUT_KERNEL = """
import sys
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import PathFinder


tried = []


class Refuse(Loader):
    def create_module(self, spec):
        tried.append(spec.name)
        raise ImportError("blocked: " + spec.name)

    def exec_module(self, module):
        raise ImportError("blocked: " + module.__name__)


class Blocked(MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] not in ("build123d", "OCP"):
            return None
        spec = PathFinder.find_spec(name, path)
        if spec is not None:
            spec.loader = Refuse()
        return spec


sys.meta_path.insert(0, Blocked())
sys.path.insert(0, sys.argv[1])
from cadless import level_check, pair_facts

assert not tried, tried

assert pair_facts.__file__.startswith(sys.argv[1]), pair_facts.__file__
store = pair_facts.FactStore(sys.argv[2])
fact = pair_facts.PairFact("a" * 64, "a" * 64, (10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), 0.0, 0.0, "exact")
assert store.put(fact, "s", "s")
assert store.get(fact.question, "s", "s") == fact
# Swallowed or not, an attempt to load the kernel is one too many.
assert not tried, tried
print(len(pair_facts.measuring_modules()))
"""


def test_facts_are_kept_without_importing_the_kernel(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from cadless import pair_facts

    root = Path(pair_facts.__file__).parents[1]
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _KEPT_WITHOUT_KERNEL, str(root), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert int(run.stdout) > len(pair_facts.MEASURING_MODULES)
