"""The Ed25519 public keys a deployment trusts to sign catalog packages, checked.

Apart from `cadless.catalog.signing` because the settings check every key at
startup, and the settings are imported by the catalog: this module imports
nothing of the engine.

A key passes only where it decodes, as RFC 8032 decodes one, to a point of the
curve whose multiple by eight is not the identity. A point of small order
signs nothing, and is refused because a signature under one can be forged: under
the identity, one signature verifies for every message.
"""

from __future__ import annotations

import base64
import functools
import hashlib

_P = 2**255 - 19
_D = -121665 * pow(121666, _P - 2, _P) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)
_IDENTITY = (0, 1)


def public_key_bytes(text: str) -> bytes:
    """The 32 raw bytes of the base64 public key ``text``.

    Raises ``ValueError``, saying why and never repeating ``text``, for text
    that is not base64, of another length than 32 bytes, that is not a point of
    the curve or that is a point of small order.
    """
    try:
        raw = base64.b64decode(text, validate=True)
    except ValueError:
        raise ValueError("is not base64") from None
    if len(raw) != 32:
        raise ValueError(f"is {len(raw)} bytes rather than 32")
    point = _decoded(raw)
    for _ in range(3):
        point = _added(point, point)
    if point == _IDENTITY:
        raise ValueError("is a point of small order, under which signatures can be forged")
    return raw


@functools.lru_cache(maxsize=256)
def fingerprint(text: str) -> str:
    """The sha256 hex of the raw bytes of the base64 public key ``text``; raises
    as :func:`public_key_bytes` does.

    Remembered per key, because a listing asks it of every signed item and
    checking the curve point is pure Python; a key that raises is not
    remembered, and the keys a deployment trusts are few.
    """
    return hashlib.sha256(public_key_bytes(text)).hexdigest()


def _decoded(raw: bytes) -> tuple[int, int]:
    """The point ``raw`` encodes (RFC 8032 section 5.1.3), or ``ValueError``."""
    encoded = int.from_bytes(raw, "little")
    y = encoded & ((1 << 255) - 1)
    sign = encoded >> 255
    if y >= _P:
        raise ValueError("is not a point of the curve")
    x2 = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P or (x == 0 and sign):
        raise ValueError("is not a point of the curve")
    if x % 2 != sign:
        x = _P - x
    return x, y


def _added(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    """``a + b`` on the twisted Edwards curve; the formula is complete, so it
    holds for doubling and the identity alike."""
    (x1, y1), (x2, y2) = a, b
    t = _D * x1 * x2 * y1 * y2 % _P
    x3 = (x1 * y2 + y1 * x2) * pow(1 + t, _P - 2, _P) % _P
    y3 = (y1 * y2 + x1 * x2) * pow(1 - t, _P - 2, _P) % _P
    return x3, y3
