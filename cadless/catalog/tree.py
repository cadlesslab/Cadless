"""A tree of schema-2 items as a closure: the items :mod:`cadless.closure` keys and builds.

An item places others by key; the closure names its items by labels of its own
and never takes one for a key, since it keys every leaf itself. Each item is
labelled here by its key, and a solid item placed with params of its own by its
key and those params, since it builds another solid with them. A pattern places
one member for each of its poses, named as the item names its copies.

Nothing here is keyed or checked against the store: the closure does both, and
refuses what it cannot build.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

from cadless.assembly_tree import MAX_PARTS
from cadless.catalog.item import ItemV2, SolidBody
from cadless.closure import HERE, ClosureRefused, Leaf, Members, Placement
from cadless.item_key import ItemKeyError, canonical_params


def closure_of(items: Mapping[str, ItemV2], root: str) -> dict[str, Leaf | Members]:
    """The closure ``root`` heads, from ``items`` by key; its root is labelled ``root``.

    A solid item's leaf runs its recipe with its declared params, any its
    placement gives written over them, each typed as the item declares it. A
    members item's own declared params are read and not used: its members are
    placed with params of their own, and nothing hands a parent's down.

    Raises :class:`~cadless.closure.ClosureRefused` for a root or a member whose
    key ``items`` does not hold, for an item held under another key than its
    own, for a members item placed with params, which it has nothing to hand to,
    for placed params that do not fit the types the placed item declares, and
    for a tree placing more members, each pattern copy counted, than a build may
    have parts.
    """
    if root not in items:
        raise ClosureRefused(f"the root {root} is no item of the tree")
    found: dict[str, Leaf | Members] = {}
    pending = [root]
    placed_count = 0
    while pending:
        key = pending.pop()
        if key in found:
            continue
        item = items[key]
        if item.key != key:
            raise ClosureRefused(f"the tree holds {item.id!r} under {key}, which is not its key")
        if isinstance(item.body, SolidBody):
            found[key] = _leaf(item, {})
            continue
        placements: list[Placement] = []
        for placed in item.body.members:
            # Counted before each placement is made, so a tree placing more than
            # a build may have is refused before it is expanded copy by copy.
            placed_count += len(placed.pattern) if placed.pattern is not None else 1
            if placed_count > MAX_PARTS:
                raise ClosureRefused(f"the tree places more than {MAX_PARTS} members")
            ref = placed.ref
            child = items.get(ref.key)
            if child is None:
                raise ClosureRefused(f"{item.id!r} places {ref.id!r} by {ref.key}, not in the tree")
            label = _label(child, ref.params)
            if label not in found:
                if ref.params:
                    found[label] = _leaf(child, ref.params)
                else:
                    pending.append(ref.key)
            if placed.pattern is not None:
                placements.extend(
                    Placement(name, label, tuple(pose))
                    for name, pose in zip(placed.copy_names(), placed.pattern, strict=True)
                )
            else:
                at = tuple(placed.at) if placed.at is not None else HERE
                placements.append(Placement(placed.name, label, at))
        found[key] = Members(tuple(placements))
    return found


def _label(item: ItemV2, params: Mapping[str, object]) -> str:
    """The label of ``item`` placed with ``params``: its key alone where there are none."""
    if not params:
        return item.key
    if not isinstance(item.body, SolidBody):
        raise ClosureRefused(
            f"{item.id!r} is placed with params, and a members item has nothing to hand them to"
        )
    types = item.declared_types()
    try:
        canonical = canonical_params(params, {name: types[name] for name in params})
    except (KeyError, ItemKeyError) as exc:
        raise ClosureRefused(f"{item.id!r} is placed with params it does not take: {exc}") from None
    return f"{item.key}+{hashlib.sha256(canonical).hexdigest()}"


def _leaf(item: ItemV2, placed: Mapping[str, object]) -> Leaf:
    declared = {name: param.value for name, param in item.params.items()}
    return Leaf(item.body.recipe, {**declared, **placed}, item.declared_types())
