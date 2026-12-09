"""A build's layout as its worker leaves it, written by hand for the tests that read one."""

from __future__ import annotations

#: The twelve numbers of a location that neither turns nor moves.
UNTURNED = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def placing(name, solid, path=(), ids=(), color=None, at=(0.0, 0.0, 0.0)) -> dict:
    """One part of a layout: ``name`` placing solid ``solid``, unturned, moved by ``at``."""
    location = list(UNTURNED)
    location[3], location[7], location[11] = at
    return {
        "name": name,
        "path": list(path),
        "group_ids": list(ids),
        "color": color,
        "solid": solid,
        "location": location,
    }
