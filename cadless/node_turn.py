"""A nested project written one leaf or placement at a time, in a chat turn.

The node tools work on a :class:`Draft`: a tree of :mod:`cadless.node_tree`
nodes whose leaves not yet written have no recipe. Each leaf's interface is its envelope -- the three sides, in
millimetres, it is to be built within -- so an outline is checked before any
geometry exists, and a leaf built past its envelope is reported at its path.
Once every leaf is written and none misses, the tree is written as a new
version through a :class:`NodePort`, which the caller supplies.

Kept free of the store, the worker and the model, so each operation can be
checked on its own: a generation, a measurement and the port are handed in.
Every path is kept as :func:`canonical` writes it, so a leaf named by its place
(``[1]/[0]``) or as ``name[n]`` is known by one path.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from cadless.assembly_tree import MAX_DEPTH
from cadless.closure import HERE
from cadless.node_tree import (
    LeafNode,
    Member,
    MembersNode,
    Node,
    NodeConflict,
    NodeRefused,
    Step,
    find,
    leaf_places,
    locate,
    member_name,
    node_at,
    placed,
    pose_of,
    reparametrized,
    rewritten,
    sent_names,
    split,
    with_member,
    with_steps,
    without_member,
)

#: The most members one outline call writes: a larger tree is written one
#: sub-assembly at a time, each under the path of the member it fills.
OUTLINE_MOST = 64

#: The most leaves one ``write_leaf`` call writes.
WRITE_MOST = 8

#: The most node tools one reply of the model runs, the most a turn runs, and
#: the most times a turn writes its tree as a version: each call can build, and
#: a written tree is a version, so a reply asking for more is refused, not run.
NODE_CALLS_PER_REPLY = 8
NODE_CALLS_MOST = 40
TREE_WRITES_MOST = 6

#: How far a built side may pass its envelope and still fit it: half a millimetre,
#: or one part in a hundred of the side, whichever is more.
FIT_MM = 0.5
FIT_SHARE = 0.01

#: Sides, in millimetres along X, Y and Z.
Sides = tuple[float, float, float]


class NodePort(Protocol):
    """What the node tools read and write a project's tree through."""

    def read(self) -> Node | None:
        """The tree of the project's current version, or ``None`` where it has none."""

    def write(
        self, tree: Node, envelopes: Mapping[tuple[int, ...], Sides]
    ) -> tuple[dict, Node | None]:
        """Build ``tree`` and write it as the project's new current version.

        ``envelopes`` gives each leaf's envelope by its place; a tree with a leaf
        built past one is refused, not written.

        Returns what to tell the model -- ``ok``, and ``version_id``,
        ``root_key`` and ``assembly_findings``, or ``error`` -- and the tree
        with every key filled in, or ``None`` where nothing was written yet --
        with ``pending`` true where the write is still running and may yet be
        made current.
        """


@dataclass
class Generated:
    """One leaf's recipe as a generation left it: its code, params and built sides."""

    ok: bool
    code: str | None = None
    params: Mapping[str, object] = field(default_factory=dict)
    sides: Sides | None = None
    error: str | None = None


@dataclass
class Draft:
    """The tree a turn is writing, and what is known of each node by its path.

    ``envelopes`` holds each leaf's interface, ``misses`` each leaf built past
    it. ``loaded`` is whether the tree was read from the current version yet.
    Each members node's assembly steps are the tree's own, so they are written
    and read with it.
    """

    root: Node | None = None
    envelopes: dict[str, Sides] = field(default_factory=dict)
    misses: dict[str, str] = field(default_factory=dict)
    loaded: bool = False
    # What the turn has spent: node tools run, in all and in the reply now
    # running, and trees written. ``written`` is whether a tree was.
    calls: int = 0
    reply_calls: int = 0
    writes: int = 0
    written: bool = False

    def new_reply(self) -> None:
        """Start counting the node tools of the model's next reply."""
        self.reply_calls = 0

    def count_call(self) -> None:
        """Count one node tool run, refusing it past what a reply or a turn runs."""
        if self.reply_calls >= NODE_CALLS_PER_REPLY:
            raise NodeRefused(
                f"at most {NODE_CALLS_PER_REPLY} node tools in one reply: call the rest after "
                "reading these results"
            )
        if self.calls >= NODE_CALLS_MOST:
            raise NodeRefused(
                f"at most {NODE_CALLS_MOST} node tools in a turn: tell the user what is left to do"
            )
        self.reply_calls += 1
        self.calls += 1

    def charge(self, generations: int) -> None:
        """Charge the turn one node tool for each of ``generations``, refusing them all past its most."""
        if self.calls + generations > NODE_CALLS_MOST:
            raise NodeRefused(
                f"at most {NODE_CALLS_MOST} node tools in a turn, each leaf written counting "
                "as one: write fewer, or tell the user what is left to do"
            )
        self.calls += generations

    def count_write(self) -> None:
        """Count one tree written, refusing it past what a turn writes."""
        if self.writes >= TREE_WRITES_MOST:
            raise NodeRefused(
                f"a turn writes a tree at most {TREE_WRITES_MOST} times: finish the changes "
                "and tell the user, who can ask for more in the next turn"
            )
        self.writes += 1

    def restart(self) -> None:
        """Forget the tree, as a fresh model replaces it, keeping what the turn spent."""
        self.root, self.loaded, self.written = None, True, False
        for known in (self.envelopes, self.misses):
            known.clear()

    def start(self, port: NodePort | None) -> None:
        """Read the current version's tree once, where there is a port and no tree yet."""
        if self.loaded:
            return
        self.loaded = True
        if self.root is None and port is not None:
            self.root = port.read()

    def tree(self) -> Node:
        if self.root is None:
            raise NodeConflict("there is no outline yet: write one with outline")
        return self.root

    def forget_under(self, path: str) -> None:
        """Drop what is known of ``path`` and every node under it."""
        for known in (self.envelopes, self.misses):
            for held in [p for p in known if p == path or p.startswith(f"{path}/") or not path]:
                del known[held]

    def unwritten(self) -> list[str]:
        """The path of each leaf with nothing to build it from."""
        root = self.tree()
        return [
            path_at(root, at)
            for at in leaf_places(root)
            if _unbuildable(node_at(root, at))  # type: ignore[arg-type]
        ]

    def envelopes_by_place(self) -> dict[tuple[int, ...], Sides]:
        """Each leaf's envelope, by the leaf's place in the tree."""
        root = self.tree()
        return {
            at: self.envelopes[path]
            for at in leaf_places(root)
            if (path := path_at(root, at)) in self.envelopes
        }

    def complete(self) -> bool:
        return self.root is not None and not self.unwritten() and not self.misses


def _unbuildable(leaf: LeafNode) -> bool:
    return leaf.recipe is None and not (leaf.part is not None and leaf.key is not None)


def path_at(root: Node, at: tuple[int, ...]) -> str:
    """The path that names the node at the place ``at``, as :func:`locate` reads it."""
    names, node = [], root
    for index in at:
        if not isinstance(node, MembersNode):
            raise NodeConflict("the place goes on past a leaf")
        names.append(sent_names(node)[index])
        node = node.members[index].node
    return "/".join(names)


def canonical(root: Node, path: str) -> str:
    """The one path of the node ``path`` names, however it names it."""
    return path_at(root, locate(root, path))


def _sides(value: object, what: str) -> Sides:
    try:
        numbers = tuple(float(v) for v in value)  # type: ignore[union-attr]
    except (TypeError, ValueError, OverflowError):
        numbers = ()
    if len(numbers) != 3 or not all(math.isfinite(n) and n > 0 for n in numbers):
        raise NodeRefused(f"{what} is three positive lengths in millimetres, along X, Y and Z")
    return numbers  # type: ignore[return-value]


def _pose(at: object) -> tuple[float, ...]:
    """``at`` as a pose: three numbers move a member without turning it, seven place it."""
    if at is None:
        return HERE
    if isinstance(at, (list, tuple)) and len(at) == 3:
        at = (*at, 0.0, 0.0, 0.0, 1.0)
    return pose_of(at)


def _fits(sides: Sides, room: Sides) -> bool:
    # A part may be turned a quarter on the bed, swapping width and depth.
    x, y, z = sides
    width, depth, height = room
    return z <= height and ((x <= width and y <= depth) or (y <= width and x <= depth))


def misses(built: Sides, envelope: Sides) -> str | None:
    """Where ``built`` passes ``envelope``, as a sentence, or ``None`` where it fits."""
    past = [
        f"{axis} {got:g} mm against {wanted:g}"
        for axis, got, wanted in zip("XYZ", built, envelope, strict=True)
        if got > wanted + max(FIT_MM, wanted * FIT_SHARE)
    ]
    if not past:
        return None
    return "built past its envelope: " + ", ".join(past)


# ---- the outline ---------------------------------------------------------------


@dataclass
class _Read:
    count: int = 0
    envelopes: dict[str, Sides] = field(default_factory=dict)


def _node_from(spec: object, path: str, depth: int, read: _Read) -> Node:
    if not isinstance(spec, Mapping):
        raise NodeRefused(f"{path or 'the outline'} is an object with members or an envelope")
    members = spec.get("members")
    if members is not None:
        if not isinstance(members, Sequence) or isinstance(members, str) or not members:
            raise NodeRefused(f"{path or 'the outline'}'s members are a list of at least one")
        if depth >= MAX_DEPTH:
            raise NodeRefused(f"an outline nests at most {MAX_DEPTH} levels")
        made, seen = [], set()
        for member in members:
            if not isinstance(member, Mapping):
                raise NodeRefused(f"each member of {path or 'the outline'} is an object")
            name = member_name(str(member.get("name", "")))
            if name in seen:
                raise NodeRefused(f"two members of {path or 'the outline'} are named {name!r}")
            seen.add(name)
            read.count += 1
            if read.count > OUTLINE_MOST:
                raise NodeRefused(
                    f"an outline writes at most {OUTLINE_MOST} members at once: write a larger "
                    "tree one sub-assembly at a time, outlining each under its member's path"
                )
            child = f"{path}/{name}" if path else name
            node = _node_from(member, child, depth + 1, read)
            made.append(Member(name, node, _pose(member.get("at")), None))
        return MembersNode(None, tuple(made))
    read.envelopes[path] = _sides(spec.get("envelope"), f"the envelope of {path or 'the root'}")
    return LeafNode(None, None)


def outline(
    draft: Draft, spec: object, *, under: str | None = None, room: Sides | None = None
) -> list[str]:
    """Write ``spec`` as the draft's tree, or under the member ``under`` names; its notes.

    ``spec`` is ``{"members": [...]}``, each member ``{"name", "at", and either
    "envelope": [x, y, z] for a leaf or "members": [...]}``, ``at`` three
    numbers to move it or a seven-number pose. Refused (:class:`NodeRefused`)
    for an envelope that is not three positive lengths, past ``room`` (the
    printer's, on an assembly turn), and for a members list that is empty,
    names a member twice or holds more than :data:`OUTLINE_MOST`. The notes
    name leaves whose envelopes overlap where they stand.
    """
    read = _Read()
    base = "" if under is None else canonical(draft.tree(), under)
    made = _node_from(spec, base, 0 if under is None else len(locate(draft.tree(), base)), read)
    if room is not None:
        for path, sides in read.envelopes.items():
            if not _fits(sides, room):
                raise NodeRefused(
                    f"the envelope of {path} ({' x '.join(f'{s:g}' for s in sides)} mm) does "
                    f"not fit the printer's room ({' x '.join(f'{s:g}' for s in room)} mm): cut "
                    "it into members that each fit"
                )
    if under is None:
        draft.root = made
        draft.forget_under("")
    else:
        draft.root = _replaced(draft.tree(), locate(draft.tree(), base), made)
        draft.forget_under(base)
    draft.envelopes.update(read.envelopes)
    return _overlaps(draft)


def _replaced(root: Node, at: tuple[int, ...], made: Node) -> Node:
    if not at:
        return made
    if not isinstance(root, MembersNode):
        raise NodeConflict("the place goes on past a leaf")
    members = list(root.members)
    member = members[at[0]]
    members[at[0]] = Member(
        member.name, _replaced(member.node, at[1:], made), member.pose, member.color
    )
    return MembersNode(None, tuple(members))


def _overlaps(draft: Draft) -> list[str]:
    """Pairs of sibling leaves whose envelopes, centred where they stand unturned, overlap."""
    notes: list[str] = []

    def walk(node: Node, path: str) -> None:
        if not isinstance(node, MembersNode):
            return
        names = sent_names(node)
        boxes = []
        for member, name in zip(node.members, names, strict=True):
            child = f"{path}/{name}" if path else name
            walk(member.node, child)
            sides = draft.envelopes.get(child)
            if sides is not None and tuple(member.pose[3:]) == HERE[3:]:
                boxes.append((child, member.pose[:3], sides))
        for i, (one, at_one, of_one) in enumerate(boxes):
            for other, at_other, of_other in boxes[i + 1 :]:
                if all(
                    abs(a - b) < (s + t) / 2 - FIT_MM
                    for a, b, s, t in zip(at_one, at_other, of_one, of_other, strict=True)
                ):
                    notes.append(f"the envelopes of {one} and {other} overlap where they stand")

    walk(draft.tree(), "")
    return notes


def outline_lines(draft: Draft) -> list[str]:
    """The draft's tree, one line per member: what it is, where it stands, and its state."""
    if draft.root is None:
        return []
    lines: list[str] = []

    def walk(node: Node, path: str, pose: tuple[float, ...] | None) -> None:
        where = "" if pose is None else _where(pose)
        if isinstance(node, MembersNode):
            if path:
                lines.append(f"{path}: {len(node.members)} members{where}")
            names = sent_names(node)
            for index, step in enumerate(node.steps):
                lines.append(
                    f"{path or 'root'} step {index + 1}: {step.instruction} "
                    f"({', '.join(names[p] for p in step.members)})"
                )
            for member, name in zip(node.members, sent_names(node), strict=True):
                walk(member.node, f"{path}/{name}" if path else name, member.pose)
            return
        state = (
            f"misses: {draft.misses[path]}"
            if path in draft.misses
            else "not written"
            if _unbuildable(node)
            else f"written, params {dict(node.params)}"
        )
        envelope = draft.envelopes.get(path)
        within = (
            "" if envelope is None else f", envelope {' x '.join(f'{s:g}' for s in envelope)} mm"
        )
        lines.append(f"{path or 'root'}: leaf{within}{where}, {state}")

    walk(draft.root, "", None)
    return lines


def _where(pose: tuple[float, ...]) -> str:
    moved = ", ".join(f"{v:g}" for v in pose[:3])
    turned = "" if tuple(pose[3:]) == HERE[3:] else " turned"
    return f", at ({moved}){turned}"


# ---- leaves --------------------------------------------------------------------


def leaf_brief(path: str, brief: str, envelope: Sides | None) -> str:
    """What a generation of the leaf ``path`` is asked: its brief, and the interface it keeps."""
    within = (
        ""
        if envelope is None
        else f", within an envelope of {' x '.join(f'{s:g}' for s in envelope)} mm along X, Y and Z"
    )
    return (
        f"{brief}\n\nThis is one part of a larger assembly, the member {path}: build this "
        f"part alone, one solid at its own origin{within}. Its place in the assembly is "
        "set elsewhere."
    )


def _leaf_at(draft: Draft, path: str) -> LeafNode:
    node = find(draft.tree(), path)
    if not isinstance(node, LeafNode):
        raise NodeConflict(f"{path} is made of members: write its leaves, not it")
    return node


def take(draft: Draft, path: str, made: Generated) -> str:
    """Put a generation of the leaf ``path`` into the draft; what became of it, in a sentence."""
    if not made.ok or not made.code:
        return f"failed: {made.error or 'no recipe was written'}"
    path = canonical(draft.tree(), path)
    draft.root = rewritten(draft.tree(), path, made.code, dict(made.params))
    return _held_to_envelope(draft, path, made.sides)


def _held_to_envelope(draft: Draft, path: str, sides: Sides | None) -> str:
    # The leaf at ``path`` as it was just built, measured against its envelope.
    draft.misses.pop(path, None)
    envelope = draft.envelopes.get(path)
    if envelope is not None and sides is not None:
        missed = misses(sides, envelope)
        if missed is not None:
            draft.misses[path] = missed
            return f"misses its interface: {missed}"
    return "written"


def write_leaves(
    draft: Draft, leaves: object, generate: Callable[[list[tuple[str, str]]], list[Generated]]
) -> dict[str, str]:
    """Write each leaf ``leaves`` names (``[{"path", "brief"}]``), one generation each.

    ``generate`` takes each path with the brief it is asked, and returns one
    :class:`Generated` for each, in order: the caller runs them at once. Each
    leaf is charged to the turn as one node tool, before any is generated. Each
    is checked against its envelope and reported at its path.
    """
    if not isinstance(leaves, Sequence) or isinstance(leaves, str) or not leaves:
        raise NodeRefused("leaves is a list of {path, brief}, at least one")
    if len(leaves) > WRITE_MOST:
        raise NodeRefused(f"write at most {WRITE_MOST} leaves at once")
    asked: list[tuple[str, str]] = []
    for leaf in leaves:
        if not isinstance(leaf, Mapping) or not isinstance(leaf.get("brief"), str):
            raise NodeRefused("each leaf is {path, brief}")
        path = canonical(draft.tree(), str(leaf.get("path", "")))
        _leaf_at(draft, path)
        asked.append((path, leaf_brief(path, leaf["brief"], draft.envelopes.get(path))))
    if len({path for path, _ in asked}) != len(asked):
        raise NodeRefused("each leaf is written once a call")
    draft.charge(len(asked))
    made = generate(asked)
    return {path: take(draft, path, one) for (path, _), one in zip(asked, made, strict=True)}


def recipe_of(draft: Draft, path: str) -> str:
    """The recipe of the leaf ``path`` names, which an edit of it refines."""
    leaf = _leaf_at(draft, path)
    if leaf.recipe is None:
        raise NodeConflict(f"{path} is not written yet: write it with write_leaf")
    return leaf.recipe


# ---- placements and members -------------------------------------------------------


def place(draft: Draft, path: str, at: object) -> None:
    draft.root = placed(draft.tree(), canonical(draft.tree(), path), at=_pose(at))


def add_member(draft: Draft, path: str, name: object, at: object, envelope: object) -> None:
    """Add an unwritten leaf named ``name`` with ``envelope`` to the members node ``path`` names."""
    sides = _sides(envelope, "the envelope")
    draft.root = with_member(draft.tree(), path, Member(str(name), LeafNode(None, None), _pose(at)))
    child = canonical(draft.root, f"{path}/{name}" if path else str(name))
    draft.envelopes[child] = sides


def remove_member(draft: Draft, path: str) -> None:
    path = canonical(draft.tree(), path)
    draft.root = without_member(draft.tree(), path)
    draft.forget_under(path)


def set_step(draft: Draft, path: str, index: object, instruction: object, members: object) -> None:
    """Set the assembly step at ``index`` (from 1; one past the last adds one) of the node ``path`` names.

    The step is the tree's, kept with the version the tree is written as.
    """
    path = canonical(draft.tree(), path)
    node = find(draft.tree(), path)
    if not isinstance(node, MembersNode):
        raise NodeConflict(f"{path or 'the root'} is a leaf: a step belongs to an assembly")
    if not isinstance(instruction, str) or not instruction.strip():
        raise NodeRefused("a step's instruction is a sentence")
    names = sent_names(node)
    if (
        not isinstance(members, Sequence)
        or isinstance(members, str)
        or not members
        or len(members) > len(names)
        or not all(isinstance(m, str) and m in names for m in members)
    ):
        raise NodeRefused(f"a step's members are names of {path or 'the root'}'s members")
    places = tuple(names.index(m) for m in members)
    steps = list(node.steps)
    if not isinstance(index, int) or isinstance(index, bool) or not 1 <= index <= len(steps) + 1:
        raise NodeRefused(f"a step's index is from 1 to {len(steps) + 1}")
    step = Step(instruction.strip(), places)
    if index == len(steps) + 1:
        steps.append(step)
    else:
        steps[index - 1] = step
    draft.root = with_steps(draft.tree(), path, tuple(steps))


def set_parameters(
    draft: Draft,
    path: str,
    params: object,
    measure: Callable[[str, Mapping[str, object]], Generated],
) -> str:
    """Build the leaf ``path`` names with ``params`` over its own; what became of it.

    ``measure`` builds the leaf's recipe with the params it would then have and
    gives its sides, so the leaf is held to its envelope as a written one is: a
    miss stays until a build fits, and one that did fit is caught passing it.
    A build that fails leaves the leaf as it was.
    """
    if not isinstance(params, Mapping):
        raise NodeRefused("params map each parameter's name to its value")
    path = canonical(draft.tree(), path)
    changed = reparametrized(draft.tree(), path, params)
    leaf = find(changed, path)
    if not isinstance(leaf, LeafNode) or leaf.recipe is None:
        raise NodeConflict(f"{path} has no recipe to be built again from")
    made = measure(leaf.recipe, dict(leaf.params))
    if not made.ok:
        return f"failed: {made.error or 'the leaf did not build'}"
    draft.root = changed
    return _held_to_envelope(draft, path, made.sides)


def split_member(draft: Draft, path: str, seam: Mapping[str, object]) -> None:
    """Cut the leaf ``path`` names at a seam into two members, as :func:`cadless.node_tree.split` does."""
    path = canonical(draft.tree(), path)
    draft.root = split(
        draft.tree(),
        path,
        origin=seam.get("origin"),
        normal=seam.get("normal"),
        insert_along=seam.get("insert_along"),
        clearance=seam.get("clearance"),
    )
    draft.forget_under(path)
