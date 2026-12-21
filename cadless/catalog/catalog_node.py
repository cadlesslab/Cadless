"""The node a catalog item's version holds: its key, its document and its interface.

A catalog version is not built, so it has no stored solid or tree; it is
recorded as one node of kind ``opaque``, placed as a unit and never opened,
held by the version as ``version:<id>``, so that a search by interface
(:mod:`cadless.find_item`) reaches the catalog. The node is derived here, by
the engine, from the item it describes, never from a request:

- **A schema-2 item** (the root of a format-2 import) is its own node: its item
  key, its document, and its declared interface, with each feature it offers
  from a member resolved to that member's feature, placed into the item's frame
  and listed among its own (:func:`item_node`).
- **A schema-1 item** is the opaque item it reads as
  (:func:`~cadless.catalog.opaque.opaque_document`), keyed by the item key a
  parent places it by. One that cannot be read as one -- several bodies, a list
  parameter, a unit other than the millimetre -- is still found: its node is a
  document of the same facts under :data:`LADDER_NODE`, keyed by its digest,
  which no item key can equal, so it is found and opened through its project but
  never placed by key (:func:`ladder_node`).

Either interface gives the envelope as declared, or else as the version's
recorded size, which a catalog version files in millimetres.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cadless.catalog.domains import get_domain
from cadless.catalog.item import Feature, FeatureRef, Interface, ItemV2, MembersBody
from cadless.catalog.manifest import CatalogManifest
from cadless.catalog.opaque import opaque_document
from cadless.closure import HERE, composed
from cadless.item_key import ItemKeyError, canonical_pose

#: What a schema-1 item's node document states where the item reads as no item.
LADDER_NODE = "cadless.catalog-version/1"


@dataclass(frozen=True)
class CatalogNode:
    """A catalog version's node: its key, its document, and the interface a search reads."""

    key: str
    document: dict[str, Any]
    interface: dict[str, Any]


def _envelope(declared: Sequence[float] | None, size: Sequence[float] | None) -> list | None:
    """The declared envelope, else the recorded size where every side of it is above zero."""
    if declared is not None:
        return list(declared)
    if size is not None and len(size) == 3 and min(size) > 0:
        return [float(side) for side in size]
    return None


def item_node(
    item: ItemV2, items: Mapping[str, ItemV2], size: Sequence[float] | None
) -> CatalogNode:
    """The node of the schema-2 ``item``, whose closure by key is ``items``.

    ``size`` is the version's recorded size, the envelope where none is declared.
    Each offer is resolved down its path to the feature it names, its frame
    composed through every placement on the way, and listed under the offered
    feature's name; one whose name a feature of the item's own (or an earlier
    offer) already has is passed over, the item's own standing. The recorded
    interface lists no offers, since each is among the features.

    Raises ``ValueError`` where an offer does not resolve in ``items``.
    """
    features = list(item.interface.features)
    named = {feature.name for feature in features}
    for offer in item.interface.offers:
        found = _offered(item, offer, items)
        if found.name not in named:
            features.append(found)
            named.add(found.name)
    interface = Interface(
        envelope=_envelope(item.interface.envelope, size),
        origin=item.interface.origin,
        features=features,
    )
    return CatalogNode(
        key=item.key,
        document=item.model_dump(mode="json", by_alias=True),
        interface=interface.model_dump(mode="json"),
    )


def _offered(item: ItemV2, offer: FeatureRef, items: Mapping[str, ItemV2]) -> Feature:
    """The feature ``offer`` names, with its frame in ``item``'s frame."""
    world = _ORIGIN
    holder = item
    path = list(offer.path)
    while path:
        segment = path.pop(0)
        if not isinstance(holder.body, MembersBody):
            raise ValueError(f"the offer {offer.path} goes through a solid")
        placement, pose = _placed(holder.body, segment)
        world = composed(world, pose)
        child = items.get(placement.ref.key)
        if child is None:
            raise ValueError(
                f"the offer {offer.path} places {placement.ref.key}, not in the closure"
            )
        if path:
            # Down a member's own offer, as the importer checks it.
            ref = next(
                (
                    o
                    for o in child.interface.offers
                    if o.path == path and o.feature == offer.feature
                ),
                None,
            )
            if ref is None:
                raise ValueError(f"{child.id!r} does not offer {offer.feature!r} down {path}")
            return _framed(_offered(child, ref, items), world)
        holder = child
    feature = next((f for f in holder.interface.features if f.name == offer.feature), None)
    if feature is None:
        raise ValueError(f"{holder.id!r} has no feature {offer.feature!r}")
    return _framed(feature, world)


def _placed(body: MembersBody, segment: str) -> tuple[Any, tuple[float, ...]]:
    """The placement ``segment`` names in ``body``, and the pose of that copy."""
    for placement in body.members:
        if placement.name == segment:
            return placement, tuple(placement.at) if placement.at else HERE
        names = placement.copy_names()
        if segment in names:
            return placement, tuple(placement.pattern[names.index(segment)])
    raise ValueError(f"no member is named {segment!r}")


#: The item's own frame, as a world placement: no move and no turn.
_ORIGIN = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def _framed(feature: Feature, world: tuple) -> Feature:
    """``feature`` with its frame composed after ``world``, in canonical form."""
    move, turn = composed(world, tuple(feature.frame))
    try:
        frame = list(canonical_pose([*move, *turn]))
    except ItemKeyError as exc:
        raise ValueError(f"the feature {feature.name!r} cannot be placed: {exc}") from exc
    return Feature(name=feature.name, kind=feature.kind, frame=frame, sizes=dict(feature.sizes))


def ladder_node(
    house_dir: Path, manifest: CatalogManifest, code: str, size: Sequence[float] | None
) -> CatalogNode:
    """The node of the schema-1 item in ``house_dir``, whose last script is ``code``.

    The opaque item it reads as, where it reads as one; else a document of its
    id, name, domain, the unit its script is written in, that script and its
    envelope, under :data:`LADDER_NODE` and keyed by the SHA-256 of its canonical
    JSON. ``size`` is the last version's recorded size, in millimetres.
    """
    try:
        document = opaque_document(house_dir)
        item_like = Interface.model_validate(document["interface"])
    except (ValueError, OSError):
        document = None
    if document is not None:
        envelope = _envelope(item_like.envelope, size)
        return CatalogNode(
            key=document["key"],
            document=document,
            interface=Interface(envelope=envelope).model_dump(mode="json"),
        )
    envelope = _envelope(None, size)
    document = {
        "node": LADDER_NODE,
        "id": manifest.id,
        "name": manifest.name,
        "domain": manifest.domain,
        "units": get_domain(manifest.domain).authoring_units,
        "recipe": code,
        "envelope": envelope,
    }
    canonical = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return CatalogNode(
        key=hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        document=document,
        interface=Interface(envelope=envelope).model_dump(mode="json"),
    )
