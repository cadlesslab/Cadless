"""A build of several parts as the members nodes that place its solids.

Kept apart from the store and the kernel: what the nodes of a build are follows
from its layout and the keys of its solids alone, as the item key definitions
say, so it can be worked out and checked without either.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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


def build_nodes(parts: Sequence[dict], part_keys: Sequence[str]) -> BuildNodes:
    """The members nodes of a build whose layout is ``parts``, its solids keyed ``part_keys``.

    ``parts`` as :func:`cadless.assembly_tree.kit_record` reads them, and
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
        document = {"definitions": DEFINITIONS_VERSION, "kind": "members", "members": members}
        key = item_key(document)
        if key not in nodes:
            nodes[key] = MembersNode(key, document)
            for at, (child, pose) in enumerate(placed):
                rows[(key, str(at))] = Member(key, str(at), child, pose)
        return key

    root = node(())
    return BuildNodes(root, tuple(nodes.values()), tuple(rows.values()))
