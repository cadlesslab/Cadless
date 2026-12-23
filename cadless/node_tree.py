"""A version's tree of nodes, addressed by path and changed in memory.

Kept apart from the store, the worker and any route: what a path names, what a
change makes of a tree, and the keys of the members nodes it re-keys to follow
from the tree and the keys of its leaves alone, so they can be checked without
any of those.

A tree is a root :data:`Node`. A node read from the store carries its key; one
a change touched, and every node above it, carries ``None`` until it is built
and re-keyed, while every node a change did not touch keeps the key it had.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace

from cadless.api_subset import RESULT_VARIABLE
from cadless.closure import (
    HERE,
    ClosureRefused,
    Leaf,
    Members,
    PartOf,
    Placement,
    Stored,
    check_name,
)
from cadless.item_key import ItemKeyError, canonical_pose
from cadless.members import members_document

__all__ = ["HERE"]

#: The label the root is sent under: a root leaf is a part read back under it.
ROOT = "root"

#: The most steps one members node records, and the most characters of one's
#: instruction: far past any assembly a person follows, a bound on what a tree
#: document may be made to hold.
STEPS_MOST = 256
STEP_TEXT_MOST = 500
#: The categories of the line and paragraph separators, which break a line as a
#: control character does though they are none.
_BREAKS = frozenset({"Zl", "Zp"})

#: The n-th member of one name, as the item format names a pattern's copies.
_NTH = re.compile(r"(?P<name>.+)\[(?P<n>0|[1-9][0-9]{0,8})\]")

#: The most characters of a name the asker gave that a refusal quotes.
_SHOWN = 40

#: A member by its place among its parent's members, whatever it is named.
_PLACE = re.compile(r"\[(?P<n>0|[1-9][0-9]{0,8})\]")


class NodeNotFound(LookupError):
    """The path names no node of the tree."""


class NodeRefused(ValueError):
    """The path or the change cannot be read as given."""


class NodeConflict(ValueError):
    """The change is well formed but cannot be made to this tree."""


@dataclass(frozen=True)
class LeafNode:
    """A solid: ``recipe`` built with ``params``, each typed as ``types`` says.

    ``part`` marks one solid of a recipe that builds several: such a leaf is
    held by its key alone, since its recipe builds the whole and not it.
    ``part_at`` is, for such a leaf, where the build of the whole first places
    it: its place among the build's solids and that place's location, as
    :class:`~cadless.closure.PartOf` reads them; ``None`` where the store kept
    no record of it, as for parts stored before it was kept.
    ``recipe`` is ``None`` for a node that has none to be built from.
    ``types`` ``None`` types each param as the recipe's literal writes it.
    """

    key: str | None
    recipe: str | None
    params: Mapping[str, object] = field(default_factory=dict)
    types: Mapping[str, str] | None = None
    part: int | None = None
    part_at: tuple[int, tuple[float, ...]] | None = None


@dataclass(frozen=True)
class Member:
    """``node``, named ``name`` in the members node holding it, at ``pose`` there."""

    name: str
    node: Node
    pose: tuple[float, ...] = HERE
    color: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Step:
    """One assembly step of a members node: what to do, and the members it puts on.

    Members by their place among the node's members, not by name: a name is the
    one a build sends a member under, ``p[1]`` among several of one name, and it
    moves when a member before it is removed, where a place is moved with it.
    """

    instruction: str
    members: tuple[int, ...]


@dataclass(frozen=True)
class MembersNode:
    """An item made of others, each where its member places it, put on in ``steps``' order.

    The steps are not part of the node's document, so not of its key: they say
    how a person puts the item together, not what it is, and are recorded with
    the version whose tree this is (:func:`tree_steps`).
    """

    key: str | None
    members: tuple[Member, ...]
    steps: tuple[Step, ...] = ()


Node = LeafNode | MembersNode


# ---- paths -------------------------------------------------------------------


def parse_path(path: str) -> tuple[str, ...]:
    """``path`` as its segments; the empty path, the root, is none.

    Raises :class:`NodeRefused` for an empty segment, as ``a//b`` or a path
    ending in ``/`` holds: no member is named nothing.
    """
    if path == "":
        return ()
    segments = tuple(path.split("/"))
    if any(segment == "" for segment in segments):
        raise NodeRefused(f"the path {_shown(path)} holds an empty segment")
    return segments


def locate(root: Node, path: str) -> tuple[int, ...]:
    """The place of the node ``path`` names: the index of each member down to it.

    A segment names the one member of exactly that name; else, written
    ``name[n]``, the n-th (from 0) of the members named ``name``; else, written
    ``[n]``, the n-th member whatever its name, which reaches a member whose
    name a path cannot spell. Raises :class:`NodeRefused` where a plain name is
    shared by more than one member, since it then names none of them, and
    :class:`NodeNotFound` where a segment names no member, or goes on past a
    leaf.
    """
    at: list[int] = []
    node = root
    segments = parse_path(path)
    for depth, segment in enumerate(segments):
        if not isinstance(node, MembersNode):
            within = _shown("/".join(segments[:depth])) if depth else "the root"
            raise NodeNotFound(f"{within} is a leaf: it has no member {_shown(segment)}")
        index = _member_index(node, segment)
        at.append(index)
        node = node.members[index].node
    return tuple(at)


def _member_index(node: MembersNode, segment: str) -> int:
    named = [i for i, member in enumerate(node.members) if member.name == segment]
    if len(named) == 1:
        return named[0]
    if named:
        raise NodeRefused(
            f"{len(named)} members are named {_shown(segment)}: name one as name[n], from 0"
        )
    place = _PLACE.fullmatch(segment)
    if place is not None:
        if int(place["n"]) < len(node.members):
            return int(place["n"])
        raise NodeNotFound(f"there is no member {_shown(segment)}: it holds {len(node.members)}")
    nth = _NTH.fullmatch(segment)
    if nth is not None:
        same = [i for i, member in enumerate(node.members) if member.name == nth["name"]]
        if int(nth["n"]) < len(same):
            return same[int(nth["n"])]
    raise NodeNotFound(f"no member is named {_shown(segment)}")


def node_at(root: Node, at: tuple[int, ...]) -> Node:
    """The node at the place ``at``, as :func:`locate` gives it."""
    node = root
    for index in at:
        if not isinstance(node, MembersNode):
            raise NodeNotFound("the place goes on past a leaf")
        node = node.members[index].node
    return node


def find(root: Node, path: str) -> Node:
    """The node ``path`` names, as :func:`locate` reads it."""
    return node_at(root, locate(root, path))


def member_name(name: str) -> str:
    """``name`` as a new member may be named, or :class:`NodeRefused`.

    A name is a part's, as a build reads one back, and a path segment: so no
    ``/``, and no ending ``[n]``, which a path reads as the n-th of a name.
    """
    try:
        check_name(name, "the member")
    except ClosureRefused as refused:
        raise NodeRefused(str(refused)) from None
    if "/" in name or _NTH.fullmatch(name) or _PLACE.fullmatch(name):
        raise NodeRefused(
            f"the member is named {_shown(name)}: a name holds no '/' and does not end in [n], "
            "which a path reads as one member of several"
        )
    return name


# ---- changes -----------------------------------------------------------------


def _changed(node: Node, at: tuple[int, ...], change: Callable[[Node], Node]) -> Node:
    """``node`` with ``change`` made to the node at ``at``.

    The changed node, and each above it, loses its key; every other keeps it.
    """
    if not at:
        made = change(node)
        return replace(made, key=None)
    if not isinstance(node, MembersNode):
        raise NodeNotFound("the place goes on past a leaf")
    members = list(node.members)
    member = members[at[0]]
    members[at[0]] = replace(member, node=_changed(member.node, at[1:], change))
    return replace(node, key=None, members=tuple(members))


def _member_changed(root: Node, path: str, change: Callable[[Member], Member | None]) -> Node:
    """``root`` with ``change`` made to the member ``path`` names; ``None`` removes it."""
    at = locate(root, path)
    if not at:
        raise NodeRefused("the root is placed by no member")

    def in_parent(parent: Node) -> Node:
        if not isinstance(parent, MembersNode):
            raise NodeNotFound("the place goes on past a leaf")
        members = list(parent.members)
        made = change(members[at[-1]])
        steps = parent.steps
        if made is None:
            del members[at[-1]]
            steps = _steps_without(steps, at[-1])
        else:
            members[at[-1]] = made
        if not members:
            raise NodeRefused("removing the last member would leave its parent placing nothing")
        return replace(parent, key=None, members=tuple(members), steps=steps)

    return _changed(root, at[:-1], in_parent)


def pose_of(at: object) -> tuple[float, ...]:
    """``at`` as a canonical pose; raises :class:`NodeRefused` where it is not one."""
    try:
        return canonical_pose(at)  # type: ignore[arg-type]
    except (ItemKeyError, TypeError, ValueError) as refused:
        raise NodeRefused(f"the pose cannot be used: {refused}") from None


def placed(
    root: Node,
    path: str,
    *,
    at: object = None,
    color: tuple[float, ...] | None = None,
    uncolored: bool = False,
) -> Node:
    """``root`` with the member ``path`` names placed at ``at``, coloured ``color``.

    What is not given is kept; ``uncolored`` takes its colour away. Raises
    :class:`NodeRefused` where nothing is given, or a colour and ``uncolored``
    both are.
    """
    if at is None and color is None and not uncolored:
        raise NodeRefused("nothing to change: give a pose, a colour, or uncolored")
    if color is not None and uncolored:
        raise NodeRefused("a colour and uncolored are not both given")
    pose = None if at is None else pose_of(at)

    def change(member: Member) -> Member:
        return replace(
            member,
            pose=member.pose if pose is None else pose,
            color=None if uncolored else (member.color if color is None else tuple(color)),
        )

    return _member_changed(root, path, change)


def reparametrized(root: Node, path: str, params: Mapping[str, object]) -> Node:
    """``root`` with the leaf ``path`` names built with ``params`` over its own.

    Raises :class:`NodeConflict` where the node is not a leaf with a recipe of
    its own -- a members node, or one solid of a recipe that builds several,
    whose params are the whole recipe's -- and :class:`NodeRefused` for a name
    the leaf has no param of.
    """
    at = locate(root, path)
    leaf = node_at(root, at)
    if not isinstance(leaf, LeafNode):
        raise NodeConflict("only a leaf has parameters: this node is made of members")
    if leaf.part is not None:
        raise NodeConflict(
            "this leaf is one part of a script that builds several, so it has no parameters "
            "of its own: it can be moved, recoloured, copied or removed, not reparametrized"
        )
    if leaf.recipe is None:
        raise NodeConflict("this leaf has no recipe to be built again from")
    unknown = sorted(set(params) - set(leaf.params))
    if unknown:
        raise NodeRefused(f"the leaf has no parameter named {_shown(unknown[0])}")
    return _changed(root, at, lambda node: replace(node, params={**leaf.params, **params}))


def rewritten(root: Node, path: str, recipe: str, params: Mapping[str, object]) -> Node:
    """``root`` with the leaf ``path`` names built from ``recipe`` with ``params``.

    Its types are read from the recipe's literal, as a new leaf's are. Raises
    :class:`NodeConflict` where the node is made of members.
    """
    at = locate(root, path)
    if not isinstance(node_at(root, at), LeafNode):
        raise NodeConflict("only a leaf has a recipe: this node is made of members")
    return _changed(root, at, lambda node: LeafNode(None, recipe, dict(params)))


#: The members a seam makes of a leaf, in the order ``split_and_join`` returns its halves.
HALVES = ("behind", "ahead")

#: The six directions a part may go in along, as ``split_and_join`` reads them.
_AXES = frozenset(
    tuple(sign if i == axis else 0 for i in range(3)) for axis in range(3) for sign in (1, -1)
)


def _finite(number: float) -> bool:
    # An int past what a float holds is no more a length than infinity is.
    try:
        return math.isfinite(number)
    except OverflowError:
        return False


def _three(value: object, what: str) -> tuple[float, float, float]:
    try:
        numbers = tuple(float(v) for v in value)  # type: ignore[union-attr]
    except (TypeError, ValueError, OverflowError):
        numbers = ()
    if len(numbers) != 3 or not all(math.isfinite(n) for n in numbers):
        raise NodeRefused(f"{what} is three finite numbers, in millimetres along X, Y and Z")
    return numbers  # type: ignore[return-value]


def half_recipe(
    recipe: str,
    *,
    origin: tuple[float, float, float],
    normal: tuple[float, float, float],
    insert_along: tuple[int, int, int],
    clearance: float,
    keep: str,
) -> str:
    """``recipe`` with a closing line that cuts its result at the seam and keeps one half.

    The cut is :func:`~cadless.joinery.split_and_join`'s, so the two halves'
    recipes, built apart, give the pair one call gives; each calls the helper,
    so each is keyed on its source.
    """
    plane = f"Plane(origin={tuple(origin)!r}, z_dir={tuple(normal)!r})"
    return (
        recipe.rstrip("\n")
        + "\nfrom build123d import Plane\n"
        + f"{RESULT_VARIABLE} = split_and_join({RESULT_VARIABLE}, {plane}, "
        + f"{tuple(insert_along)!r}, {clearance!r}, keep={keep!r})\n"
    )


def split(
    root: Node,
    path: str,
    *,
    origin: object,
    normal: object,
    insert_along: object,
    clearance: object,
) -> Node:
    """``root`` with the leaf ``path`` names cut at a seam into two members.

    The seam is the plane through ``origin`` facing ``normal``, joined as
    :func:`~cadless.joinery.split_and_join` joins it, the halves going together
    along ``insert_along``, one of the six axis directions, with ``clearance``.
    The leaf becomes a members node where it stood, holding :data:`HALVES`, each
    at the identity pose and each a leaf of its own built from
    :func:`half_recipe`, with the leaf's params: so a half is rebuilt alone, and
    the pair is checked as any two members are. Whether the part can be cut
    there is the helper's to say, when the halves are built.

    Raises :class:`NodeRefused` for a seam that cannot be written as given, and
    :class:`NodeConflict` where the node is not a leaf with a recipe of its own.
    """
    at_origin = _three(origin, "the seam's origin")
    facing = _three(normal, "the seam's normal")
    if math.hypot(*facing) == 0:
        raise NodeRefused("the seam's normal is three finite numbers, not all nought")
    axis = tuple(insert_along) if isinstance(insert_along, (list, tuple)) else None
    if axis is None or not all(isinstance(v, int) and not isinstance(v, bool) for v in axis):
        axis = None
    if axis not in _AXES:
        raise NodeRefused(
            "insert_along is one of the six axis directions, such as [0, 0, 1] for +Z: "
            f"got {_shown(repr(insert_along))}"
        )
    if (
        isinstance(clearance, bool)
        or not isinstance(clearance, (int, float))
        or not _finite(clearance)
    ):
        raise NodeRefused("the clearance is a finite number of millimetres")
    at = locate(root, path)
    leaf = node_at(root, at)
    if not isinstance(leaf, LeafNode):
        raise NodeConflict("only a leaf is cut at a seam: this node is made of members")
    if leaf.part is not None:
        raise NodeConflict(
            "this leaf is one part of a script that builds several, so it has no recipe of "
            "its own to cut: cut the script it is part of"
        )
    if leaf.recipe is None:
        raise NodeConflict("this leaf has no recipe to be cut")
    halves = tuple(
        Member(
            name,
            LeafNode(
                None,
                half_recipe(
                    leaf.recipe,
                    origin=at_origin,
                    normal=facing,
                    insert_along=axis,  # type: ignore[arg-type]
                    clearance=float(clearance),
                    keep=name,
                ),
                dict(leaf.params),
                leaf.types,
            ),
        )
        for name in HALVES
    )
    return _changed(root, at, lambda node: MembersNode(None, halves))


def _shown(name: str) -> str:
    """``name`` as a refusal quotes it: cut short, as it is the asker's own text."""
    return repr(name if len(name) <= _SHOWN else name[:_SHOWN] + "...")


def with_member(root: Node, path: str, member: Member) -> Node:
    """``root`` with ``member`` added to the members node ``path`` names.

    Raises :class:`NodeRefused` for a name :func:`member_name` refuses, and
    :class:`NodeConflict` where that node is a leaf or already holds a member
    of that name.
    """
    member_name(member.name)
    at = locate(root, path)
    holder = node_at(root, at)
    if not isinstance(holder, MembersNode):
        raise NodeConflict("a leaf holds no members: add the member to an assembly")
    if any(held.name == member.name for held in holder.members):
        raise NodeConflict(f"a member is already named {_shown(member.name)}")
    member = replace(member, pose=pose_of(member.pose))
    return _changed(root, at, lambda node: replace(node, members=(*node.members, member)))


def without_member(root: Node, path: str) -> Node:
    """``root`` without the member ``path`` names."""
    return _member_changed(root, path, lambda member: None)


def with_steps(root: Node, path: str, steps: tuple[Step, ...]) -> Node:
    """``root`` with the members node ``path`` names put on in ``steps``.

    Raises :class:`NodeConflict` where that node is a leaf, and
    :class:`NodeRefused` for steps :func:`checked_steps` refuses.
    """
    at = locate(root, path)
    holder = node_at(root, at)
    if not isinstance(holder, MembersNode):
        raise NodeConflict(f"{path or 'the root'} is a leaf: a step belongs to an assembly")
    checked = checked_steps(holder, steps)
    if checked == holder.steps:
        return root
    return _changed(root, at, lambda node: replace(node, steps=checked))


def checked_steps(node: MembersNode, steps: tuple[Step, ...]) -> tuple[Step, ...]:
    """``steps`` once each is one a members node records; :class:`NodeRefused` otherwise.

    At most :data:`STEPS_MOST` steps; each an instruction of one line, at most
    :data:`STEP_TEXT_MOST` characters with no control character or line or
    paragraph separator (a line break in
    one would read as a line of its own wherever steps are listed), and at least
    one of ``node``'s members, by place, each once. So a step lists at most every
    member, and what a tree's steps can weigh is bounded by its members.
    """
    if len(steps) > STEPS_MOST:
        raise NodeRefused(f"an assembly records at most {STEPS_MOST} steps")
    for step in steps:
        text = step.instruction
        if (
            not isinstance(text, str)
            or not text.strip()
            or len(text) > STEP_TEXT_MOST
            or any(
                unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in _BREAKS
                for ch in text
            )
        ):
            raise NodeRefused(
                f"a step's instruction is one line of at most {STEP_TEXT_MOST} characters"
            )
        places = step.members
        if (
            not places
            or len(set(places)) != len(places)
            or not all(type(p) is int and 0 <= p < len(node.members) for p in places)
        ):
            raise NodeRefused("a step's members are members of the assembly, each named once")
    return tuple(steps)


def _steps_without(steps: tuple[Step, ...], removed: int) -> tuple[Step, ...]:
    """``steps`` once the member at ``removed`` is gone: it leaves every step, a step
    left with none is dropped, and each member after it moves one place down."""
    kept = []
    for step in steps:
        places = tuple(p - (p > removed) for p in step.members if p != removed)
        if places:
            kept.append(Step(step.instruction, places))
    return tuple(kept)


def tree_steps(root: Node) -> list[dict]:
    """Each members node's steps by its place, as a version records them: JSON."""
    found: list[dict] = []

    def walk(node: Node, at: tuple[int, ...]) -> None:
        if isinstance(node, LeafNode):
            return
        if node.steps:
            found.append(
                {
                    "at": list(at),
                    "steps": [
                        {"instruction": s.instruction, "members": list(s.members)}
                        for s in node.steps
                    ],
                }
            )
        for index, member in enumerate(node.members):
            walk(member.node, (*at, index))

    walk(root, ())
    return found


def with_tree_steps(root: Node, recorded: object) -> Node:
    """``root`` with the steps a version recorded (:func:`tree_steps`) put back by place.

    Keys are kept: steps are no part of them. A record that does not read as
    steps of this tree -- a place that is no members node, a step this node
    would refuse -- is passed over rather than failing the read, since a tree
    reads whole without its steps.
    """
    if not isinstance(recorded, list):
        return root
    for entry in recorded:
        try:
            at = tuple(entry["at"])
            steps = tuple(Step(s["instruction"], tuple(s["members"])) for s in entry["steps"])
            holder = node_at(root, at)
            if not isinstance(holder, MembersNode):
                continue
            checked = checked_steps(holder, steps)
        except (KeyError, TypeError, ValueError, IndexError, NodeNotFound):
            continue
        root = _put(root, at, lambda node, checked=checked: replace(node, steps=checked))
    return root


def _put(node: Node, at: tuple[int, ...], change: Callable[[Node], Node]) -> Node:
    """``node`` with ``change`` made at ``at``, every key kept."""
    if not at:
        return change(node)
    members = list(node.members)  # type: ignore[union-attr]
    members[at[0]] = replace(members[at[0]], node=_put(members[at[0]].node, at[1:], change))
    return replace(node, members=tuple(members))


def same_tree(one: Node, other: Node, *, steps: bool = True) -> bool:
    """Whether ``one`` and ``other`` are the same tree, whatever keys they carry;
    with ``steps`` false, whatever steps they carry too."""
    if isinstance(one, LeafNode) or isinstance(other, LeafNode):
        return replace(one, key=None) == replace(other, key=None)
    return (
        (not steps or one.steps == other.steps)
        and len(one.members) == len(other.members)
        and all(
            (a.name, a.pose, a.color) == (b.name, b.pose, b.color)
            and same_tree(a.node, b.node, steps=steps)
            for a, b in zip(one.members, other.members, strict=True)
        )
    )


# ---- building and re-keying --------------------------------------------------


def sent_names(node: MembersNode) -> list[str]:
    """The name each member of ``node`` is built under, in its order.

    Its own, where no other member shares it; else ``name[n]``, the n-th of
    that name, as a path names it: a build reads two parts of one name back as
    one, so each is built apart. Raises :class:`NodeConflict` where one so
    named would meet another member's name.
    """
    shared = {name for name, n in Counter(m.name for m in node.members).items() if n > 1}
    seen: Counter[str] = Counter()
    names = []
    for member in node.members:
        if member.name in shared:
            names.append(f"{member.name}[{seen[member.name]}]")
            seen[member.name] += 1
        else:
            names.append(member.name)
    if len(set(names)) != len(names):
        raise NodeConflict(
            "two members of one name cannot be built apart: another member is named as "
            "one of them would be, name[n]"
        )
    return names


@dataclass(frozen=True)
class Closure:
    """A tree as a closure to build: its items by label, its root's label, and each label's path.

    ``paths`` names each label's node by its path from the root, as
    :func:`locate` reads one, for what is said of a label to be said of it.
    """

    items: dict[str, Leaf | Members | Stored]
    root: str
    paths: dict[str, str]
    #: What builds each :class:`Stored` label, where the tree records it: for a
    #: script to write, never for a build, which reads the part by its key.
    parts: dict[str, PartOf] = field(default_factory=dict)

    def told(self, said: str) -> str:
        """``said``, with each label it quotes told as its node's path."""
        for label, path in self.paths.items():
            said = said.replace(repr(label), repr(path or "the root"))
        return said


def to_closure(root: Node) -> Closure:
    """``root`` as a closure to build.

    Each node is labelled by the places of the members down to it, which no
    name spells, so two nodes are never one label however their members are
    named; members are built under :func:`sent_names`. A leaf with a recipe of
    its own is sent as that recipe, read from the store where it holds it; one
    solid of a recipe that builds several is sent by its key, since its recipe
    builds the whole. Raises :class:`NodeConflict` for a node that is neither.
    """
    items: dict[str, Leaf | Members | Stored] = {}
    paths: dict[str, str] = {}
    parts: dict[str, PartOf] = {}

    def label_of(node: Node, label: str, path: str) -> str:
        paths[label] = path
        if isinstance(node, MembersNode):
            placements = []
            names = sent_names(node)
            for index, (member, name) in enumerate(zip(node.members, names, strict=True)):
                child = label_of(
                    member.node, f"{label}/{index}", f"{path}/{name}" if path else name
                )
                placements.append(Placement(name, child, tuple(member.pose), _colour(member.color)))
            items[label] = Members(tuple(placements))
        elif node.part is not None and node.key is not None:
            items[label] = Stored(node.key)
            if node.recipe is not None and node.part_at is not None:
                place, location = node.part_at
                parts[label] = PartOf(
                    node.recipe, dict(node.params), node.types, place, tuple(location)
                )
        elif node.recipe is not None:
            items[label] = Leaf(node.recipe, dict(node.params), node.types)
        else:
            raise NodeConflict("a node of this tree has neither a recipe nor a stored solid")
        return label

    label_of(root, ROOT, "")
    return Closure(items, ROOT, paths, parts)


def _colour(color: tuple[float, ...] | None) -> tuple[float, float, float, float] | None:
    return None if color is None else tuple(color)  # type: ignore[return-value]


def leaf_places(root: Node) -> Iterator[tuple[int, ...]]:
    """The place of each leaf, depth first in members order: the order a build places them."""

    def walk(node: Node, at: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
        if isinstance(node, LeafNode):
            yield at
            return
        for index, member in enumerate(node.members):
            yield from walk(member.node, (*at, index))

    yield from walk(root, ())


def part_names(root: Node) -> list[tuple[str, list[str]]]:
    """Each leaf's own name and the names of the members it sits in, in :func:`leaf_places` order.

    The names a build of the tree gives its parts: each member under
    :func:`sent_names`, as its files name it.
    """
    out = []
    for at in leaf_places(root):
        node, names = root, []
        for index in at:
            if not isinstance(node, MembersNode):
                raise NodeNotFound("the place goes on past a leaf")
            names.append(sent_names(node)[index])
            node = node.members[index].node
        out.append((names[-1], names[:-1]))
    return out


@dataclass(frozen=True)
class Rekeyed:
    """A tree with every key filled in, and the members nodes and rows to record.

    ``key`` is its root's. ``documents`` holds each members node written anew
    once by key, after the nodes it places; ``rows`` places each of their
    members, named by its place among its parent's members; ``leaves`` is each
    leaf key once, and ``kept`` each members node kept as it was read, already
    recorded with its rows.
    """

    key: str
    root: Node
    documents: tuple[tuple[str, dict], ...]
    rows: tuple[tuple[str, str, str, tuple[float, ...]], ...]
    leaves: tuple[str, ...]
    kept: tuple[str, ...] = ()


def rekeyed(root: Node, leaf_keys: Mapping[tuple[int, ...], str]) -> Rekeyed:
    """``root`` with each leaf keyed as ``leaf_keys`` says by its place, and its members nodes re-keyed.

    A leaf ``leaf_keys`` does not name keeps its own key, and a members node
    that has a key and whose members all keep theirs keeps it: its document is
    the one recorded under it. Any other members node's document is written by
    :func:`~cadless.members.members_document`, as a build's are, listing each
    member's name, key and pose, and its colour where it has one, so its key
    changes with any of theirs. Raises :class:`NodeConflict` where a leaf has
    no key either way.
    """
    documents: dict[str, dict] = {}
    rows: dict[tuple[str, str], tuple[str, str, str, tuple[float, ...]]] = {}
    leaves: dict[str, None] = {}
    kept: dict[str, None] = {}

    def keyed(node: Node, at: tuple[int, ...]) -> tuple[str, Node]:
        if isinstance(node, LeafNode):
            key = leaf_keys.get(at, node.key)
            if key is None:
                raise NodeConflict("a leaf of the tree was not built, so it has no key")
            leaves[key] = None
            return key, replace(node, key=key)
        made = [keyed(member.node, (*at, index)) for index, member in enumerate(node.members)]
        members = tuple(
            replace(member, node=child)
            for member, (_, child) in zip(node.members, made, strict=True)
        )
        if node.key is not None and all(
            key == was.node.key for (key, _), was in zip(made, node.members, strict=True)
        ):
            kept[node.key] = None
            return node.key, replace(node, members=members)
        listed = []
        for member, (child, _) in zip(members, made, strict=True):
            entry: dict[str, object] = {
                "name": member.name,
                "key": child,
                "pose": list(member.pose),
            }
            if member.color is not None:
                entry["color"] = list(member.color)
            listed.append(entry)
        key, document = members_document(listed)
        if key not in documents:
            documents[key] = document
            for index, (member, (child, _)) in enumerate(zip(members, made, strict=True)):
                rows[(key, str(index))] = (key, str(index), child, member.pose)
        return key, MembersNode(key, members, node.steps)

    key, made = keyed(root, ())
    return Rekeyed(
        key, made, tuple(documents.items()), tuple(rows.values()), tuple(leaves), tuple(kept)
    )


def described(node: Node, *, name: str | None = None, member: Member | None = None) -> dict:
    """``node`` as a route answers it: its key and kind, a leaf's params, a members node's members."""
    out: dict[str, object] = {"name": name, "key": node.key}
    if member is not None:
        out["pose"] = list(member.pose)
        out["color"] = None if member.color is None else list(member.color)
    if isinstance(node, LeafNode):
        out["kind"] = "solid"
        out["params"] = dict(node.params)
        out["part"] = node.part
    else:
        out["kind"] = "members"
        out["members"] = [described(m.node, name=m.name, member=m) for m in node.members]
        if node.steps:
            names = sent_names(node)
            out["steps"] = [
                {"instruction": s.instruction, "members": [names[p] for p in s.members]}
                for s in node.steps
            ]
    return out
