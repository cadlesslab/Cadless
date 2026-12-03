"""Small GLB and PNG files shaped the way the engine writes them, and ways to break them."""

from __future__ import annotations

import json
import struct
import zlib


def gltf(**changes) -> dict:
    """One triangle's positions: one buffer, one view, one accessor, one node."""
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    document.update(changes)
    return document


def glb(document: dict | None = None, *, binary: bytes = bytes(36)) -> bytes:
    """``document`` and ``binary`` as one binary glTF, laid out as glTF 2 says."""
    text = json.dumps(gltf() if document is None else document).encode()
    text += b" " * (-len(text) % 4)
    binary += bytes(-len(binary) % 4)
    length = 12 + 8 + len(text) + 8 + len(binary)
    return (
        struct.pack("<4sII", b"glTF", 2, length)
        + struct.pack("<II", len(text), 0x4E4F534A)
        + text
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(width: int = 1, height: int = 1, *, extra: bytes = b"") -> bytes:
    """A still RGBA PNG whose header gives these sides, with pixel data for at most 4 x 4."""
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = (b"\x00" + bytes(4 * min(width, 4))) * min(height, 4)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + extra
        + _chunk(b"IDAT", zlib.compress(rows))
        + _chunk(b"IEND", b"")
    )


def animation_chunk() -> bytes:
    return _chunk(b"acTL", struct.pack(">II", 1000, 0))


def text_chunk() -> bytes:
    return _chunk(b"tEXt", b"Comment\x00made elsewhere")


def values(parsed: object) -> int:
    """How many objects, arrays and numbers a parsed JSON value holds."""
    if isinstance(parsed, dict):
        return 1 + sum(values(item) for item in parsed.values())
    if isinstance(parsed, list):
        return 1 + sum(values(item) for item in parsed)
    return int(isinstance(parsed, (int, float)) and not isinstance(parsed, bool))


def motion(parts: int) -> bytes:
    """A motion the viewport plays over parts 0 to ``parts - 1``, each lifted off."""
    return json.dumps(
        {
            "order": list(range(parts)),
            "releases": [[]] + [[0, 0, 1]] * (parts - 1),
            "stretch": [1] * parts,
            "explode_fraction": 0.35,
        }
    ).encode()
