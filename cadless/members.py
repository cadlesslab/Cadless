"""A build of several parts as the members nodes that place its solids.

Kept apart from the store and the kernel: what the nodes of a build are follows
from its layout and the keys of its solids alone, as the item key definitions
say, so it can be worked out and checked without either.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

# The tree's own checks of a name and a colour, so a layout's are held to what
# a part list's are.
from cadless.assembly_tree import MAX_DEPTH, MAX_PARTS, _is_colour, _is_name, placed_at
from cadless.item_key import DEFINITIONS_VERSION, item_key, location_pose

#: Where a group is placed in the node holding it: nowhere else, since each of
#: its parts carries its whole location.
IDENTITY = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class MembersNode:
    """A members node: its key, and the members document it is the key of."""

    key: str
    document: dict


@dataclass(frozen=True)
class Member:
    """One row placing ``child`` in ``parent``, named by its place among the parent's members."""

    parent: str
    name: str
    child: str
    pose: tuple[float, ...]


@dataclass(frozen=True)
class BuildNodes:
    """A build's root, its members nodes, and the rows placing every member.

    Each node once, however many times the build holds it, and every node
    after the nodes it places, so they can be written in this order.
    """

    root: str
    nodes: tuple[MembersNode, ...]
    rows: tuple[Member, ...]


#: The most members nodes one build may make: itself and each group in it.
#: Fewer of them hold two or more members than a build has parts, and at most one
#: per part holds a single part, so a layout in which no group but the build holds
#: a lone group makes no more than twice as many. Groups that each hold one group
#: are what can make more, and a layout of them past this is refused. Each
#: node is a row, held for its version and let go of with it, so their number is
#: held before any part is stored.
MAX_NODES = 2 * MAX_PARTS


def members_document(members: Sequence[dict], steps: Sequence[dict] = ()) -> tuple[str, dict]:
    """The key and document of a members node placing ``members``, put on in ``steps``.

    Each member is ``{"name", "key", "pose"}``, with ``"color"`` where it has
    one, in the node's order; each step ``{"instruction", "members"}``, its
    members by name. One form for every writer of a members node, so the same
    members key alike however they were reached. A node with no steps writes
    none, so it keys as a node did before steps were recorded.
    """
    document = {"definitions": DEFINITIONS_VERSION, "kind": "members", "members": list(members)}
    if steps:
        document["steps"] = [dict(step) for step in steps]
    return item_key(document), document


def node_count(parts: Sequence[dict]) -> int:
    """The most members nodes :func:`build_nodes` makes of ``parts``: the build,
    and each group of its parts, though two groups alike make one node."""
    groups = {
        tuple(part["group_ids"][: depth + 1])
        for part in parts
        for depth in range(len(part["group_ids"]))
    }
    return len(groups) + 1


def build_nodes(parts: Sequence[dict], part_keys: Sequence[str]) -> BuildNodes:
    """The members nodes of a build whose layout is ``parts``, its solids keyed ``part_keys``.

    ``parts`` as :func:`kit_record` reads them, and
    ``part_keys`` the key of each distinct solid by its number. The build is the
    root; each named group of its parts is a node of its own, placed at
    :data:`IDENTITY` in the node holding it; each part is a member placing its
    solid where its location says. Members follow the build's order, a group
    where its first part is.

    Raises ``ItemKeyError`` where a location or a document has no key, and
    ``IndexError`` where a part places a solid ``part_keys`` has no key for.
    """
    held: dict[tuple[int, ...], list[tuple[str, object]]] = {(): []}
    names: dict[tuple[int, ...], str] = {}
    for place, part in enumerate(parts):
        ids = tuple(part["group_ids"])
        for depth in range(len(ids)):
            group = ids[: depth + 1]
            if group not in held:
                held[group] = []
                names[group] = part["path"][depth]
                held[ids[:depth]].append(("group", group))
        held[ids].append(("part", place))

    nodes: dict[str, MembersNode] = {}
    rows: dict[tuple[str, str], Member] = {}

    def node(group: tuple[int, ...]) -> str:
        members, placed = [], []
        for kind, which in held[group]:
            if kind == "group":
                member = {"name": names[which], "key": node(which), "pose": list(IDENTITY)}
            else:
                part = parts[which]
                member = {
                    "name": part["name"],
                    "key": part_keys[part["solid"]],
                    "pose": list(location_pose(part["location"])),
                }
                if part["color"] is not None:
                    member["color"] = list(part["color"])
            members.append(member)
            placed.append((member["key"], tuple(member["pose"])))
        key, document = members_document(members)
        if key not in nodes:
            nodes[key] = MembersNode(key, document)
            for at, (child, pose) in enumerate(placed):
                rows[(key, str(at))] = Member(key, str(at), child, pose)
        return key

    root = node(())
    return BuildNodes(root, tuple(nodes.values()), tuple(rows.values()))


def kit_record(raw: Any) -> list[dict] | None:
    """``raw`` as the layout of a build of several parts, or ``None`` where it is not one.

    One entry per part, in the tree's order, with exactly ``name``, ``path``,
    ``group_ids``, ``color``, ``solid`` and ``location``, as a kit's parts carry
    them; keys it does not know are dropped. ``solid`` is the place of the
    distinct solid the part places, the solids numbered as the parts first place
    them, so that a solid's number is the one its key is made from; and
    ``location`` is a turn and a move, no farther than :data:`~cadless.assembly_tree.FARTHEST` from the
    origin, as the engine places a part. Each group id stands for one group, with
    one name under one parent wherever it appears. Anything else refuses the
    whole layout, as :func:`~cadless.assembly_tree.parts_record` refuses its
    list: a layout with a hole in it places the parts after the hole wrongly.
    """
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_PARTS:
        return None
    record: list[dict] = []
    solids = 0
    groups: dict[int, tuple[str, tuple[int, ...]]] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        name, path, ids, color, solid, location = (
            entry.get(k) for k in ("name", "path", "group_ids", "color", "solid", "location")
        )
        if not _is_name(name) or (color is not None and not _is_colour(color)):
            return None
        if not isinstance(path, list) or len(path) > MAX_DEPTH or not all(map(_is_name, path)):
            return None
        if not isinstance(ids, list) or len(ids) != len(path) or not all(map(_is_count, ids)):
            return None
        for depth, (label, group) in enumerate(zip(path, ids, strict=True)):
            if groups.setdefault(group, (label, tuple(ids[:depth]))) != (label, tuple(ids[:depth])):
                return None
        if not _is_count(solid) or solid > solids or not placed_at(location):
            return None
        solids += solid == solids
        record.append(
            {
                "name": name,
                "path": list(path),
                "group_ids": list(ids),
                "color": None if color is None else [float(c) for c in color],
                "solid": solid,
                "location": [float(v) for v in location],
            }
        )
    return record


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0
