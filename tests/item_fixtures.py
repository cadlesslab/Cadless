"""Schema-2 item documents for the tests that read them.

Built as plain mappings, the way they travel, and keyed with the engine's own
key library, so a test that edits one after keying it is testing a key that no
longer matches rather than a fixture that forgot to key.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from cadless.item_key import item_key

RECIPE = "from build123d import Box\n\nparams = {'w': 10.0}\n\nresult = Box(params['w'], 10, 10)\n"
IDENTITY = [0, 0, 0, 0, 0, 0, 1]


def keyed(document: Mapping) -> dict:
    """``document`` with its ``key`` set to the item key of the rest of it."""
    found = {name: value for name, value in document.items() if name != "key"}
    found["key"] = item_key(found)
    return found


def interface(features: Iterable[Mapping] = (), offers: Iterable[Mapping] = ()) -> dict:
    return {"envelope": None, "origin": None, "features": list(features), "offers": list(offers)}


def feature(name: str, kind: str = "bore") -> dict:
    return {"name": name, "kind": kind, "frame": list(IDENTITY), "sizes": {"diameter": 5.0}}


def leaf(
    item_id: str = "plate",
    *,
    recipe: str = RECIPE,
    params: Mapping | None = None,
    units: str = "mm",
    domain: str = "mechanical",
    features: Iterable[Mapping] = (),
) -> dict:
    """A keyed item whose body is one solid."""
    return keyed(
        {
            "schema": 2,
            "id": item_id,
            "name": item_id.replace("-", " ").title(),
            "domain": domain,
            "units": units,
            "params": dict(params) if params is not None else {"w": {"type": "float", "value": 10}},
            "interface": interface(features),
            "body": {"kind": "solid", "recipe": recipe},
        }
    )


def member(
    name: str,
    of: Mapping,
    *,
    at: Sequence[float] | None = IDENTITY,
    pattern: Sequence[Sequence[float]] | None = None,
    params: Mapping | None = None,
    **extra,
) -> dict:
    """A placement of the item ``of``, referred to by its id and key."""
    found = {
        "name": name,
        "ref": {"id": of["id"], "params": dict(params or {}), "key": of["key"]},
        "at": None if pattern is not None else (list(at) if at is not None else None),
        "pattern": [list(p) for p in pattern] if pattern is not None else None,
        "release": None,
        "use": "unit",
    }
    found.update(extra)
    return found


def assembly(
    item_id: str,
    members: Iterable[Mapping],
    *,
    offers: Iterable[Mapping] = (),
    steps: Iterable[Mapping] = (),
    joints: Iterable[Mapping] = (),
    units: str = "mm",
    domain: str = "mechanical",
) -> dict:
    """A keyed item whose body is members."""
    return keyed(
        {
            "schema": 2,
            "id": item_id,
            "name": item_id,
            "domain": domain,
            "units": units,
            "params": {},
            "interface": interface(offers=offers),
            "body": {
                "kind": "members",
                "members": list(members),
                "joints": list(joints),
                "steps": list(steps),
            },
        }
    )
