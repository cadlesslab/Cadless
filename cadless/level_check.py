"""Checks a tree of items one level at a time, answering each meeting of two solids once.

A members node is checked over its direct members as rigid bodies: a member
that is itself members is built by its own level and placed whole, so its
parts' order among themselves is that level's question, not this one's. Two
members whose boxes stand farther apart than any mating tolerance share
nothing and are asked nothing. A near pair is opened one level down -- the
members of each, placed where they stand -- and its near pairs opened again,
until two leaves meet. The level's order is then measured with every near
pair's answer handed in, so a member is probed against another whole only
where that answer is not whole: a meeting the kernel could not measure, two
leaves of one member each sharing volume with the other member, or a bound
within the mating tolerance the level's measurement will not take.

Every leaf pair of a tree belongs to exactly one level -- the deepest node
holding both -- so a level never measures what another measured, and a node
reached twice, in one tree or across trees, is a level ruled once.

- **A meeting is answered from the store only where rounding cannot change the
  answer.** Each meeting is one :func:`~cadless.pair_facts.question`, named at
  a placement rounded to a millionth, and the tree places the two exactly where
  it places them. Where the two placements differ by more than the kernel's
  arithmetic can tell apart, a fact may stand for the meeting only when it says
  the two stand clear of each other by more than any mating tolerance and more
  than the rounding can move a point of the second; any other meeting is
  measured where the tree places it, and that answer is not kept.
- **A certificate can only make a check stricter.** It is a list of pair facts,
  and only an exact fact whose question this check asks, at a placement
  rounding does not move, is matched. A share ``spot_check`` of the matched
  facts, at least one, is measured, drawn where whoever wrote the certificate
  cannot know which; one disagreement voids it. A fact that could make a check
  pass -- the two clear of each other, a gap, a free heading -- is measured
  whatever the certificate says; only a fact saying the two share volume, which
  can only refuse, is taken unmeasured from one that was not voided. Nothing
  from a certificate is kept, nor is a level resting on one. ``spot_check`` of
  zero leaves it unused.
- **The clock bounds the whole check.** A tree placing more than ``MAX_PARTS``
  leaves, or deeper than ``MAX_DEPTH`` levels, is refused before anything is
  measured or opened; opening a pair is remembered by the two keys and where
  one stands from the other, so a pattern opens once; and the clock is read
  as pairs are opened, as leaves are gathered and as meetings are measured.
  Past it, what is left is reported unchecked.
- **Keys are taken as given.** A node's key must be the one its rows digest to
  (as the store's node rows are), and each solid must come from the API's own
  solid store: the store files what it is told is a node's or a solid's.
- **The kernel is not here.** A :class:`Measurer` measures; this module decides
  what to ask, so the same decisions run wherever the solids are.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from cadless.assembly_check import MATING_TOLERANCE_MOST_MM, OVERLAP_EPSILON_MM3
from cadless.assembly_measure import MEASUREMENT_TIME_BUDGET_SECONDS, ORDER_PROBE_BUDGET
from cadless.assembly_tree import MAX_DEPTH, MAX_PARTS
from cadless.closure import _turn_rows
from cadless.item_key import canonical_pose, jcs
from cadless.pair_facts import EXACT, FactStore, PairFact, compose, invert, question, unit

#: A pose that leaves what it places where it is.
HERE = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
#: How far a gap measured again may stand from a certificate's and still agree:
#: the kernel's noise on a distance, far below any tolerance a gap is read at.
AGREE_MM = 1e-6
#: How far a shared volume may: the same noise, over the faces it lies between.
AGREE_MM3 = 1e-6
#: How far two placements of one solid may move a point of it and still be one
#: placement: a hundredth of the distance at which the kernel takes two points
#: to be one, so no answer it gives can tell them apart, while arithmetic on
#: placements a millionth apart leaves far more than this.
SAME_PLACE_MM = 1e-9
#: The most meetings one check writes to the store: a bound on what any one
#: tree, however it was made, adds to it.
MOST_WRITTEN = 20_000

Box = tuple[float, float, float, float, float, float]
Question = tuple[str, str, tuple[float, ...]]
#: A member as a level measures it: its key, its pose in the level's frame, and
#: every leaf under it at its pose in the member's own frame. One key is one
#: rigid body wherever it is placed, so a measurer may build it once.
Body = tuple[str, tuple[float, ...], Sequence[tuple[str, tuple[float, ...]]]]
#: A meeting of two leaves: its question, where the second stands from the first
#: exactly, how far that is from the question's rounded placement at most, and
#: where the question's first and second leaf stand in the frame it was found in.
Meeting = tuple[Question, tuple[float, ...], float, tuple[float, ...], tuple[float, ...]]


@dataclass(frozen=True)
class Row:
    """The item keyed ``child``, named ``name`` in its parent, at ``pose`` in the parent's frame.

    ``pose`` is made canonical, as an item's placement is.
    """

    name: str
    child: str
    pose: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pose", canonical_pose(self.pose))


class Measurer(Protocol):
    """What the kernel answers for a check, on the solids it holds by leaf key."""

    def box(self, leaf: str) -> Box | None:
        """A box, lowest corner then highest, the leaf at no placement cannot reach out of."""

    def digest(self, leaf: str) -> str:
        """The sha256 of the bytes the leaf's solid is measured from."""

    def pair(self, a: str, b: str, rel: Sequence[float]) -> tuple[float, float] | None:
        """The volume ``a`` and ``b`` share, and how far apart they stand, ``b`` at ``rel`` from ``a``.

        ``None`` where the kernel cannot say.
        """

    def placed(
        self, a: str, at_a: Sequence[float], b: str, at_b: Sequence[float]
    ) -> tuple[float, float] | None:
        """As :meth:`pair`, with ``a`` at ``at_a`` and ``b`` at ``at_b`` in one frame."""

    def level(
        self,
        names: Sequence[str],
        bodies: Sequence[Body],
        known: Mapping[tuple[int, int], tuple[float | None, float | None, bool]],
        time_budget: float,
        probe_budget: int,
    ) -> dict:
        """The level's measurements as a dict with at least ``order`` and ``unchecked``.

        ``known`` answers pairs of members already measured: the volume they
        share, how far apart they stand, and whether that was measured or only
        bounded. Nothing it does may outlast ``time_budget``.
        """


@dataclass
class TreeCheck:
    """What a check of a tree found.

    ``levels`` holds, per members node, its member names and its measurements;
    ``measured`` every question put to the kernel at its rounded placement, and
    ``measured_where_placed`` how many meetings were measured where the tree
    places them instead; ``certificate`` how many facts were supplied, how many
    were taken, and whether it was voided.
    """

    root: str
    levels: dict[str, dict] = field(default_factory=dict)
    measured: list[Question] = field(default_factory=list)
    measured_where_placed: int = 0
    reused: int = 0
    levels_reused: int = 0
    certificate: dict = field(default_factory=dict)
    unchecked: list[str] = field(default_factory=list)

    @property
    def ruled(self) -> bool:
        """Whether every level's order was established and nothing was left unchecked."""
        return not self.unchecked and all(
            level["measured"].get("order") is not None and not level["measured"].get("unchecked")
            for level in self.levels.values()
        )


class _OutOfTime(Exception):
    pass


def check_tree(
    root: str,
    tree: Mapping[str, Sequence[Row]],
    measurer: Measurer,
    store: FactStore | None = None,
    *,
    certificate: Sequence[PairFact] = (),
    spot_check: float = 0.0,
    time_budget: float = MEASUREMENT_TIME_BUDGET_SECONDS,
    probe_budget: int = ORDER_PROBE_BUDGET,
    _draw: random.Random | None = None,
) -> TreeCheck:
    """Check the tree under ``root``, ``tree`` mapping each members node to its rows.

    A key ``tree`` does not map is a leaf. ``time_budget`` is the whole
    check's, every level and every pair; ``probe_budget`` each level's own.
    The spot check's sample is drawn from the system's randomness; ``_draw``
    replaces it in tests alone.

    Raises ``ValueError`` where ``spot_check`` is not a share from 0 to 1, or a
    node reaches itself.
    """
    if not (isinstance(spot_check, (int, float)) and 0.0 <= spot_check <= 1.0):
        raise ValueError("spot_check is a share from 0 to 1")
    check = _Check(root, tree, measurer, store, time_budget, probe_budget)
    return check.run(certificate, float(spot_check), _draw or random.SystemRandom())


class _Check:
    def __init__(self, root, tree, measurer, store, time_budget, probe_budget) -> None:
        self.root, self.tree, self.measurer, self.store = root, tree, measurer, store
        self.deadline = time.monotonic() + time_budget
        self.probe_budget = probe_budget
        self.result = TreeCheck(root=root)
        self._boxes: dict[str, Box | None] = {}
        self._reach: dict[str, float] = {}
        self._leaves: dict[str, list[tuple[str, tuple[float, ...]]]] = {}
        self._opened: dict[tuple, list] = {}
        self._near: dict[str, dict[tuple[int, int], list]] = {}
        #: Each meeting's answer: shared volume, gap, and whether it rests on a
        #: certificate. Keyed by question and where its two leaves stand.
        self.answers: dict[tuple, tuple[float, float, bool]] = {}
        self.written = 0

    def clock(self) -> None:
        if time.monotonic() >= self.deadline:
            raise _OutOfTime

    # -- the tree ------------------------------------------------------------

    def nodes(self) -> list[str]:
        """Every members node under the root, each once, deepest first, walked without recursion.

        Raises ``ValueError`` where a node reaches itself.
        """
        order: list[str] = []
        state: dict[str, int] = {}  # 1 on the way down, 2 once placed
        stack: list[tuple[str, int]] = [(self.root, 0)]
        while stack:
            key, at = stack.pop()
            if key not in self.tree:
                continue
            if at == 0:
                if state.get(key) == 2:
                    continue
                if state.get(key) == 1:
                    raise ValueError(f"the node {key[:12]} reaches itself")
                state[key] = 1
            rows = self.tree[key]
            if at < len(rows):
                stack.append((key, at + 1))
                child = rows[at].child
                if state.get(child) == 1:
                    raise ValueError(f"the node {key[:12]} reaches itself")
                stack.append((child, 0))
            else:
                state[key] = 2
                order.append(key)
        return order

    def sizes(self, nodes: list[str]) -> tuple[dict[str, int], dict[str, int]]:
        """Each node's leaf count and depth, from the nodes deepest first."""
        count: dict[str, int] = {}
        depth: dict[str, int] = {}
        for key in nodes:
            count[key] = sum(count.get(row.child, 1) for row in self.tree[key])
            depth[key] = 1 + max(depth.get(row.child, 0) for row in self.tree[key])
        return count, depth

    def box(self, key: str) -> Box | None:
        """``key``'s box in its own frame: a leaf's as measured, a node's round its members'.

        A node's is filled in once its members' are, deepest first.
        """
        if key not in self._boxes:
            self._boxes[key] = self.measurer.box(key)
        return self._boxes[key]

    def node_box(self, key: str) -> None:
        boxes = [self.placed_box(row.child, row.pose) for row in self.tree[key]]
        self._boxes[key] = (
            None
            if not boxes or any(box is None for box in boxes)
            else (
                *(min(box[i] for box in boxes) for i in range(3)),
                *(max(box[i + 3] for box in boxes) for i in range(3)),
            )
        )

    def reach(self, key: str) -> float:
        """How far from its own origin any point of ``key`` can lie, read off its box."""
        if key not in self._reach:
            box = self.box(key)
            self._reach[key] = (
                math.inf
                if box is None
                else math.sqrt(sum(max(abs(box[i]), abs(box[i + 3])) ** 2 for i in range(3)))
            )
        return self._reach[key]

    def placed_box(self, key: str, pose: Sequence[float]) -> Box | None:
        """A box ``key`` placed at ``pose`` cannot reach out of: its box, its corners placed."""
        box = self.box(key)
        if box is None:
            return None
        # Each axis of the placed box from the turn's rows: the corner lowest
        # along a row takes each side's low end where the row's entry is
        # positive, so no corner need be placed one by one.
        low, high = [], []
        # On the turn at unit length, as the kernel places it: off unit length
        # the rows scale, and a box far from its origin comes out too small.
        for row, at in zip(_turn_rows(unit(pose[3:])), pose[:3], strict=True):
            low.append(at + sum(r * (box[i] if r >= 0 else box[i + 3]) for i, r in enumerate(row)))
            high.append(at + sum(r * (box[i + 3] if r >= 0 else box[i]) for i, r in enumerate(row)))
        return (*low, *high)

    def leaves(self, key: str) -> list[tuple[str, tuple[float, ...]]]:
        """Every leaf under ``key`` at its pose in ``key``'s frame, gathered once a key."""
        if key not in self.tree:
            return [(key, HERE)]
        if key not in self._leaves:
            gathered = []
            for row in self.tree[key]:
                self.clock()
                gathered.extend(
                    (leaf, compose(row.pose, at)) for leaf, at in self.leaves(row.child)
                )
            self._leaves[key] = gathered
        return self._leaves[key]

    def content(self, nodes: list[str]) -> dict[str, str]:
        """Each key's digest of every solid under it and where it is placed, deepest first."""
        digests: dict[str, str] = {}

        def of(key: str) -> str:
            if key in digests:
                return digests[key]
            return self.measurer.digest(key)

        for key in nodes:
            rows = [[row.name, row.child, list(row.pose), of(row.child)] for row in self.tree[key]]
            digests[key] = hashlib.sha256(jcs(rows)).hexdigest()
        return digests

    # -- opening pairs ---------------------------------------------------------

    def meetings(self, key_a: str, key_b: str, rel: tuple[float, ...]) -> list:
        """Every near leaf meeting under ``key_b`` at ``rel`` from ``key_a``, in ``key_a``'s frame.

        Each entry is a :data:`Meeting`, or ``(None, bound)`` for two leaves
        or members whose boxes stand ``bound`` apart. Remembered by the two
        keys and ``rel``, so a pattern repeated anywhere in the tree opens once.
        The tree's depth is bounded before this is called, which bounds how
        deep it goes.
        """
        remembered = (key_a, key_b, rel)
        self.clock()
        if remembered in self._opened:
            return self._opened[remembered]
        gap = _box_gap(self.placed_box(key_a, HERE), self.placed_box(key_b, rel))
        if gap is not None and gap > MATING_TOLERANCE_MOST_MM:
            found: list = [(None, gap)]
        elif key_a not in self.tree and key_b not in self.tree:
            asked, exact = question(key_a, HERE, key_b, rel)
            forward = asked[0] == key_a and (key_a != key_b or exact == compose(HERE, rel))
            at_first, at_second = (HERE, rel) if forward else (rel, HERE)
            found = [(asked, exact, self.drift(asked, exact), at_first, at_second)]
        else:
            # Opened one level down: each side's members where they stand.
            sides_a = (
                [(row.child, row.pose) for row in self.tree[key_a]]
                if key_a in self.tree
                else [(key_a, HERE)]
            )
            sides_b = (
                [(row.child, compose(rel, row.pose)) for row in self.tree[key_b]]
                if key_b in self.tree
                else [(key_b, rel)]
            )
            found = []
            for child_a, at_a in sides_a:
                back = invert(at_a)
                for child_b, at_b in sides_b:
                    opened = self.meetings(child_a, child_b, compose(back, at_b))
                    found.extend(_into(opened, at_a, self.clock))
        self._opened[remembered] = found
        return found

    def drift(self, asked: Question, exact: tuple[float, ...]) -> float:
        """How far a point of the question's second solid can move between ``exact`` and the
        question's rounded placement: the turn between them over the solid's reach, and the
        step between their origins."""
        rounded = asked[2]
        if tuple(exact) == tuple(rounded):
            return 0.0
        # Both turns at unit length before they are compared: a canonical
        # turn may stand millionths off it, and read as it is that would hide
        # a turn of as much between the two. A turn of angle t moves a point at
        # distance r by 2 r sin(t / 2), and for unit quaternions that is at
        # most twice the distance between them (q and -q being one turn):
        # read off the difference, not off a cosine, which near one cannot
        # tell a millionth of a turn from none.
        one, other = unit(exact[3:]), unit(rounded[3:])
        sign = 1.0 if sum(e * r for e, r in zip(one, other, strict=True)) >= 0 else -1.0
        turned = 2.0 * math.sqrt(
            math.fsum((e - sign * r) ** 2 for e, r in zip(one, other, strict=True))
        )
        step = math.sqrt(sum((e - r) ** 2 for e, r in zip(exact[:3], rounded[:3], strict=True)))
        return turned * self.reach(asked[1]) + step

    # -- the check ---------------------------------------------------------

    def run(self, certificate, spot_check, draw) -> TreeCheck:
        nodes = self.nodes()
        empty = next((key for key in nodes if not self.tree[key]), None)
        if empty is not None:
            self.result.unchecked.append(f"pairs: the node {empty[:12]} places nothing")
            return self.result
        count, depth = self.sizes(nodes)
        if self.root in count and count[self.root] > MAX_PARTS:
            self.result.unchecked.append(
                f"pairs: the tree places {count[self.root]} parts and a check takes "
                f"no more than {MAX_PARTS}"
            )
            return self.result
        if self.root in depth and depth[self.root] > MAX_DEPTH:
            self.result.unchecked.append(
                f"pairs: the tree is {depth[self.root]} levels deep and a check takes "
                f"no more than {MAX_DEPTH}"
            )
            return self.result
        try:
            self.measure_tree(nodes, certificate, spot_check, draw)
        except _OutOfTime:
            self.result.unchecked.append("pairs: the check ran out of time")
        return self.result

    def measure_tree(self, nodes, certificate, spot_check, draw) -> None:
        for key in nodes:
            self.clock()
            self.node_box(key)
        content = self.content(nodes)
        pending: dict[str, list[Row]] = {}
        for key in nodes:
            rows = list(self.tree[key])
            stored = (
                None if self.store is None else self.store.level(key, content[key], _members(rows))
            )
            if stored is not None:
                self.result.levels[key] = {"names": [row.name for row in rows], "measured": stored}
                self.result.levels_reused += 1
                continue
            pending[key] = rows
            near: dict[tuple[int, int], list] = {}
            placed = [self.placed_box(row.child, row.pose) for row in rows]
            for i in range(len(rows)):
                back = invert(rows[i].pose)
                for j in range(i + 1, len(rows)):
                    # Settled by the two boxes as the level places them, before
                    # anything is composed: a node of many members has many
                    # pairs, nearly all of them apart.
                    if (j - i) % 256 == 0:
                        self.clock()
                    gap = _box_gap(placed[i], placed[j])
                    if gap is not None and gap > MATING_TOLERANCE_MOST_MM:
                        continue
                    opened = self.meetings(
                        rows[i].child, rows[j].child, compose(back, rows[j].pose)
                    )
                    if not any(entry[0] is not None for entry in opened):
                        continue
                    if rows[i].child in self.tree or rows[j].child in self.tree:
                        near[(i, j)] = _into(opened, rows[i].pose, self.clock)
                    else:
                        near[(i, j)] = [_at_rows(entry, rows[i], rows[j]) for entry in opened]
            self._near[key] = near
        meetings = {
            _meeting(entry): entry
            for near in self._near.values()
            for found in near.values()
            for entry in found
            if entry[0] is not None
        }
        self.answer(meetings, certificate, spot_check, draw)
        for key, rows in pending.items():
            self.check_level(key, rows, content[key])

    def answer(self, meetings, certificate, spot_check, draw) -> None:
        """Answer every meeting: from the store, from the certificate where it may, else measured."""
        exact_at_rounded = {entry[0] for entry in meetings.values() if entry[2] <= SAME_PLACE_MM}
        facts: dict[Question, PairFact] = {}
        stored: set[Question] = set()
        if self.store is not None:
            for asked in sorted({entry[0] for entry in meetings.values()}):
                self.clock()
                kept = self.store.get(asked, *self.solids(asked))
                if kept is not None:
                    facts[asked] = kept
                    stored.add(asked)
        overlaps = self.take_certificate(
            certificate, spot_check, draw, exact_at_rounded - set(facts), facts
        )
        for meeting, (asked, _exact, drift, at_first, at_second) in sorted(meetings.items()):
            fact = facts.get(asked)
            if fact is not None and drift <= SAME_PLACE_MM:
                self.answers[meeting] = (fact.shared, fact.gap, False)
                self.result.reused += asked in stored
            elif (
                fact is not None
                and fact.shared == 0
                and fact.gap > MATING_TOLERANCE_MOST_MM + drift
            ):
                # Clear by more than any tolerance a gap is read at, and by
                # more than the rounding moves a point: the same at either place.
                # The gap handed on is the least it can be where the tree
                # places the two, so a walk never steps past it.
                self.answers[meeting] = (0.0, fact.gap - drift, False)
                self.result.reused += asked in stored
            elif asked in overlaps and drift <= SAME_PLACE_MM:
                # Shares volume, so it touches: whatever gap the certificate
                # wrote, none is taken from it.
                self.answers[meeting] = (overlaps[asked].shared, 0.0, True)
            elif drift <= SAME_PLACE_MM:
                fact = self.measure(asked)
                if fact is not None:
                    facts[asked] = fact
                    self.answers[meeting] = (fact.shared, fact.gap, False)
            else:
                self.clock()
                measured = _measures(self.measurer.placed(asked[0], at_first, asked[1], at_second))
                self.result.measured_where_placed += 1
                if measured is not None:
                    self.answers[meeting] = (*measured, False)

    def solids(self, asked: Question) -> tuple[str, str]:
        return self.measurer.digest(asked[0]), self.measurer.digest(asked[1])

    def measure(self, asked: Question) -> PairFact | None:
        """Put ``asked`` to the kernel at its rounded placement, and keep its answer."""
        self.clock()
        measured = _measures(self.measurer.pair(*asked))
        self.result.measured.append(asked)
        if measured is None:
            return None
        fact = PairFact(*asked, shared=measured[0], gap=measured[1], proof=EXACT)
        if self.store is not None and self.written < MOST_WRITTEN:
            if self.store.put(fact, *self.solids(asked)):
                self.written += 1
        return fact

    def take_certificate(self, certificate, spot_check, draw, askable, facts) -> dict:
        """The facts of ``certificate`` that may be taken unmeasured: those saying two solids share
        volume, from a certificate the spot check did not void. Every fact it measures is kept in
        ``facts``, as the kernel measured it."""
        matched = [
            fact
            for fact in certificate
            if isinstance(fact, PairFact) and fact.proof == EXACT and fact.question in askable
        ]
        report = {"supplied": len(certificate), "taken": 0, "voided": False}
        self.result.certificate = report
        if not matched or spot_check == 0.0:
            return {}
        size = min(len(matched), max(1, math.ceil(spot_check * len(matched))))
        for fact in draw.sample(matched, size):
            measured = facts.get(fact.question) or self.measure(fact.question)
            if measured is None:
                return {}
            facts[fact.question] = measured
            if not _agrees(fact, measured):
                report["voided"] = True
                return {}
        taken = {
            fact.question: fact
            for fact in matched
            if fact.question not in facts and fact.shared > OVERLAP_EPSILON_MM3
        }
        report["taken"] = len(taken)
        return taken

    def check_level(self, key: str, rows: list[Row], content: str) -> None:
        names = [row.name for row in rows]
        known: dict[tuple[int, int], tuple[float | None, float | None, bool]] = {}
        hinted = False
        for pair, found in self._near[key].items():
            shared, gap, measured, whole, sharing = 0.0, math.inf, True, True, 0
            for entry in found:
                if entry[0] is None:
                    if entry[1] < gap:
                        gap, measured = entry[1], False
                    continue
                answer = self.answers.get(_meeting(entry))
                if answer is None:
                    whole = False
                    break
                hinted = hinted or answer[2]
                shared += answer[0]
                sharing += answer[0] > OVERLAP_EPSILON_MM3
                if answer[1] < gap:
                    gap, measured = answer[1], True
            # Two leaves of one member each sharing volume with the other member
            # may share the same volume of it, and a sum would count it twice:
            # the kernel measures that pair whole instead.
            if whole and sharing < 2:
                known[pair] = (shared, gap, measured)
        remaining = self.deadline - time.monotonic()
        if len(rows) < 2:
            measured_level = {"order": [0], "unchecked": [], "overlaps": [], "gaps": []}
        elif remaining <= 0:
            measured_level = {
                "order": None,
                "unchecked": ["order: the check ran out of time before this level"],
            }
        else:
            try:
                bodies = [(row.child, row.pose, self.leaves(row.child)) for row in rows]
            except _OutOfTime:
                bodies = None
            remaining = self.deadline - time.monotonic()
            if bodies is None or remaining <= 0:
                measured_level = {
                    "order": None,
                    "unchecked": ["order: the check ran out of time before this level"],
                }
            else:
                measured_level = self.measurer.level(
                    names, bodies, known, remaining, self.probe_budget
                )
        self.result.levels[key] = {"names": names, "measured": measured_level}
        complete = measured_level.get("order") is not None and not measured_level.get("unchecked")
        if complete and not hinted and self.store is not None:
            self.store.put_level(key, content, _members(rows), measured_level)


def _meeting(entry: Meeting) -> tuple:
    """What tells one meeting from another: its question and where its two leaves stand."""
    return entry[0], entry[3], entry[4]


def _into(found: list, at: tuple[float, ...], clock) -> list:
    """Meetings found in a member's frame, in the frame that places the member at ``at``.

    Where one leaf stands from the other does not change, so the question does
    not; only where the two stand does. ``clock`` is read as the list is
    worked through, since a remembered list can be long.
    """
    lifted = []
    for index, entry in enumerate(found):
        if index % 256 == 0:
            clock()
        lifted.append(
            entry
            if entry[0] is None
            else (entry[0], entry[1], entry[2], compose(at, entry[3]), compose(at, entry[4]))
        )
    return lifted


def _at_rows(entry, first: Row, second: Row):
    """The meeting of two leaves a node places itself, standing where its rows put them.

    To the last digit: a placement composed there and back can differ in its
    last digits, and at a contact on the edge of the kernel's tolerance the
    kernel does not answer the same for both.
    """
    if entry[0] is None:
        return entry
    ahead = entry[3] == HERE
    return (*entry[:3], *((first.pose, second.pose) if ahead else (second.pose, first.pose)))


def _members(rows: Sequence[Row]) -> list[list]:
    return [[row.name, row.child, list(row.pose)] for row in rows]


def _measures(found: object) -> tuple[float, float] | None:
    """A measurer's answer, where it is two finite measures of at least zero."""
    if not isinstance(found, tuple) or len(found) != 2:
        return None
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
        for v in found
    ):
        return None
    return float(found[0]), float(found[1])


def _box_gap(first: Box | None, second: Box | None) -> float | None:
    """How far apart two boxes stand; ``None`` where either is unknown."""
    if first is None or second is None:
        return None
    apart = [max(first[i] - second[i + 3], second[i] - first[i + 3], 0.0) for i in range(3)]
    return math.sqrt(math.fsum(d * d for d in apart))


def _agrees(supplied: PairFact, measured: PairFact) -> bool:
    """Whether a certificate's fact says what the kernel measured for its question."""
    return (
        (supplied.shared > OVERLAP_EPSILON_MM3) == (measured.shared > OVERLAP_EPSILON_MM3)
        and abs(supplied.shared - measured.shared) <= AGREE_MM3
        and abs(supplied.gap - measured.gap) <= AGREE_MM
    )
