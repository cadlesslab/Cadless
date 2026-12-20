"""The kernel's side of a check by levels: solids by leaf key, measured as a check asks.

Each solid is decoded from the bytes it is kept as, and every measurement is
made on that decoded solid, never on a fresh build: the bytes are what a store
holds and what another check will read, and binary BREP reads back as the solid
that was written. ``build123d`` is imported inside the functions, so importing
this module pulls in no kernel.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict

from cadless.assembly_measure import (
    _distance,
    _enclosing_box,
    _shape_of,
    _shared_volume,
    measure_assembly,
)

#: How many solids are fused in one call before the clock is read again: a
#: call cannot be stopped once begun, so a long list is fused a part at a time.
FUSED_AT_ONCE = 16
#: How far a fused body's box may stand from the box round its solids, as a
#: share of that box's diagonal, and still be the same space: the kernel's own
#: slack on a box, and nothing a fuse that lost or grew a solid could stay within.
FUSED_BOX_SLACK = 1e-6
#: How far a fused body's volume may stand from its solids' summed volume, as a
#: share of that sum, and still be the same space; never more than half the
#: smallest solid's volume, so no solid can be lost within it. A fuse that lost a
#: solid lying inside the others' box keeps the box and drops that solid's volume.
FUSED_VOLUME_SLACK = 1e-6


class KernelMeasurer:
    """A measurer for :func:`cadless.level_check.check_tree` over ``solids``, each leaf key's bytes.

    The bytes must be the API's own solid store's: a check files what it measures
    under their digest.
    """

    def __init__(self, solids: Mapping[str, bytes]) -> None:
        self._bytes = solids
        self._solids: dict[str, object] = {}
        self._digests: dict[str, str] = {}
        self._bodies: dict[str, object] = {}

    def solid(self, leaf: str):
        """The leaf's solid, decoded once."""
        if leaf not in self._solids:
            from cadless.solid_bytes import decode  # noqa: PLC0415 - the kernel, only once asked

            self._solids[leaf] = decode(self._bytes[leaf])
        return self._solids[leaf]

    def digest(self, leaf: str) -> str:
        if leaf not in self._digests:
            self._digests[leaf] = hashlib.sha256(self._bytes[leaf]).hexdigest()
        return self._digests[leaf]

    def box(self, leaf: str):
        found = _enclosing_box(_shape_of(self.solid(leaf)))
        return None if found is None else tuple(float(v) for v in found.Get())

    def pair(self, a: str, b: str, rel: Sequence[float]) -> tuple[float, float] | None:
        first, second = self.solid(a), self.solid(b).moved(location(rel))
        shared, gap = _shared_volume(first, second), _distance(first, second)
        if shared is None or gap is None:
            return None
        return shared, gap

    def placed(
        self, a: str, at_a: Sequence[float], b: str, at_b: Sequence[float]
    ) -> tuple[float, float] | None:
        first, second = self.solid(a).moved(location(at_a)), self.solid(b).moved(location(at_b))
        shared, gap = _shared_volume(first, second), _distance(first, second)
        if shared is None or gap is None:
            return None
        return shared, gap

    def body(self, key: str, leaves: Sequence[tuple[str, tuple[float, ...]]], deadline: float):
        """The member keyed ``key`` as one shape in its own frame, built once; ``None`` past ``deadline``.

        Its leaves fused into the space they fill together, not a compound of
        them: shared volume and a sweep's path depend on that space alone, and
        a compound of many touching solids hands every boolean of the order
        search all of their faces where the fused shape has the few its outside
        needs. The compound is used where the kernel will not fuse them, or
        where the fused shape's box is not the box round the solids or it does
        not hold each solid whole, which a fuse that lost or grew a solid would
        leave.
        """
        if key not in self._bodies:
            placed = [self.solid(leaf).moved(location(at)) for leaf, at in leaves]
            if len(placed) == 1:
                self._bodies[key] = placed[0]
            else:
                fused = _fused(placed, deadline)
                if fused is None:
                    return None
                self._bodies[key] = fused
        return self._bodies[key]

    def level(
        self,
        names: Sequence[str],
        bodies: Sequence[tuple[str, tuple[float, ...], Sequence[tuple[str, tuple[float, ...]]]]],
        known: Mapping[tuple[int, int], tuple[float | None, float | None, bool]],
        time_budget: float,
        probe_budget: int,
    ) -> dict:
        deadline = time.monotonic() + time_budget
        parts = []
        for key, at, leaves in bodies:
            body = self.body(key, leaves, deadline)
            if body is None:
                return {
                    "order": None,
                    "unchecked": ["order: the check ran out of time building its members"],
                }
            parts.append(body.moved(location(at)))
        return asdict(
            measure_assembly(
                parts,
                probe_budget=probe_budget,
                time_budget=max(0.0, deadline - time.monotonic()),
                names=list(names),
                known=known,
            )
        )


def location(pose: Sequence[float]):
    """``pose`` (x, y, z, qx, qy, qz, qw) as a build123d ``Location``."""
    from build123d import Location  # noqa: PLC0415 - the kernel, only once asked
    from OCP.gp import gp_Quaternion, gp_Trsf, gp_Vec  # noqa: PLC0415 - as above

    turn = gp_Quaternion(*pose[3:])
    turn.Normalize()
    placed = gp_Trsf()
    placed.SetTransformation(turn, gp_Vec(*pose[:3]))
    return Location(placed)


def _fused(solids, deadline: float):
    """``solids`` as the one shape they fill; their compound where that cannot be had; ``None``
    once ``deadline`` has passed."""
    from build123d import Compound  # noqa: PLC0415 - the kernel, only once asked

    compound = Compound(solids)
    fused = solids[0]
    try:
        for start in range(1, len(solids), FUSED_AT_ONCE):
            if time.monotonic() >= deadline:
                return None
            fused = fused.fuse(*solids[start : start + FUSED_AT_ONCE])
        fused = fused.clean()
    except Exception:  # noqa: BLE001 - the compound measures the same space, only slower
        return compound
    if not fused.solids() or not _same_box(fused, compound):
        return compound
    holds = _holds_every_solid(fused, solids, deadline)
    if holds is None:
        return None
    return fused if holds else compound


def _holds_every_solid(fused, solids, deadline: float) -> bool | None:
    """Whether ``fused`` holds the whole of each of ``solids``; ``None`` once ``deadline`` has
    passed.

    Told by volume where the volumes say it: the fused body filling what the
    solids fill apart, they share none and none was lost. Short of that, either
    solids share volume, which the level reports as an overlap, or one was lost,
    and each solid is then measured against the fused body. A compound would not
    do in the first case: shared volume measured against it is counted once for
    each solid holding it.
    """
    volumes = [float(solid.volume) for solid in solids]
    total = math.fsum(volumes)
    held = float(fused.volume)
    if not (math.isfinite(total) and math.isfinite(held)) or min(volumes) <= 0.0:
        return False
    slack = min(FUSED_VOLUME_SLACK * total, min(volumes) / 2)
    if held > total + slack:
        return False
    if held >= total - slack:
        return True
    for solid, volume in zip(solids, volumes, strict=True):
        if time.monotonic() >= deadline:
            return None
        shared = _shared_volume(solid, fused)
        if shared is None or shared < volume * (1.0 - FUSED_VOLUME_SLACK):
            return False
    return True


def _same_box(first, second) -> bool:
    one, other = first.bounding_box(), second.bounding_box()
    slack = FUSED_BOX_SLACK * max(1.0, float(other.diagonal))
    corners = zip(
        (one.min.X, one.min.Y, one.min.Z, one.max.X, one.max.Y, one.max.Z),
        (other.min.X, other.min.Y, other.min.Z, other.max.X, other.max.Y, other.max.Z),
        strict=True,
    )
    return all(math.isfinite(a) and abs(a - b) <= slack for a, b in corners)
