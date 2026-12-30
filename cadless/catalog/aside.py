"""The mark a loaded copy's project carries while the load that replaces it runs.

The project of the copy being replaced stays a catalog item, read-only, with
everything that links to it, and gives up the item's id to the replacement: a
project answers to one catalog id and an id to one project. What it carries
meanwhile is the id behind :data:`MARK`. Read here by whatever lists or
searches catalog ids, none of which shows a copy set aside as an item.
"""

from __future__ import annotations

from collections.abc import Mapping

#: Longer than the 128 characters every import has held an item's id to, so no
#: id a store already holds opens with it, whatever that id is made of.
MARK = "\x1f" * 129 + "replaced\x1f"


def set_aside(catalog_item_id: str | None) -> str | None:
    """The id of the item ``catalog_item_id`` marks a copy set aside of, or
    ``None`` for the id of a loaded item, or for none."""
    if catalog_item_id is None or not catalog_item_id.startswith(MARK):
        return None
    return catalog_item_id[len(MARK) :]


def listed(loaded: Mapping[int, str]) -> dict[int, str]:
    """``loaded``, each project's catalog id, without the copies set aside."""
    return {project: item for project, item in loaded.items() if set_aside(item) is None}
