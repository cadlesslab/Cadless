"""What an unverified preview's files must be before they are served (ADR-0011 rule 2)."""

from __future__ import annotations

import io
import struct

import pytest

from cadless import preview_files
from cadless.preview_files import PreviewRefused, check_glb, check_png, check_size
from tests.preview_fixtures import animation_chunk, glb, gltf, png, text_chunk, values


def _glb_ok(data: bytes) -> None:
    check_glb(io.BytesIO(data), len(data))


def _png_ok(data: bytes) -> None:
    check_png(io.BytesIO(data), len(data))


def test_a_glb_shaped_as_the_engine_writes_one_is_served():
    _glb_ok(glb())


def test_a_glb_from_a_real_build_is_served(tmp_path):
    """The check is written against the shape this engine's writer produces."""
    from build123d import Box, Compound, Pos

    from cadless.exporters import export_glb

    path = export_glb(Compound([Box(10, 10, 10), Pos(20, 0, 0) * Box(5, 5, 5)]), str(tmp_path))
    data = open(path, "rb").read()

    _glb_ok(data)


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"glTF" + bytes(10), "too short"),
        (b"glTX" + glb()[4:], "not a glTF 2"),
        (glb()[:8] + struct.pack("<I", len(glb()) + 4) + glb()[12:], "says it is"),
        (glb(gltf(images=[{"bufferView": 0, "mimeType": "image/png"}])), "images"),
        (glb(gltf(extensionsUsed=["KHR_draco_mesh_compression"])), "extensionsUsed"),
        (glb(gltf(extensionsRequired=["EXT_meshopt_compression"])), "extensionsRequired"),
        (glb(gltf(buffers=[{"byteLength": 36, "uri": "http://elsewhere/x.bin"}])), "'uri'"),
        (glb(gltf(nodes=[{"mesh": 0, "extensions": {"EXT_mesh_gpu_instancing": {}}}])), "ext"),
        (glb(gltf(buffers=[{"byteLength": 37}])), "longer than its binary chunk"),
        (
            glb(gltf(bufferViews=[{"buffer": 0, "byteOffset": 4, "byteLength": 36}])),
            "runs past its buffer",
        ),
        (
            glb(
                gltf(
                    accessors=[{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"}]
                )
            ),
            "runs past its buffer view",
        ),
        (
            glb(gltf(accessors=[{"componentType": 5126, "count": 10**9, "type": "VEC3"}])),
            "not read from the file's own bytes",
        ),
        (glb(gltf(nodes=[{"children": [1]}, {"children": [0]}])), "not a tree"),
        (glb(gltf(nodes=[{"children": [0]}])), "not a tree"),
        # A shared child and a node no root reaches cancel out in a count of
        # what the walk visits; only refusing the second parent tells them apart.
        (
            glb(gltf(nodes=[{"children": [2]}, {"children": [2]}, {}, {"children": [3]}])),
            "not a tree",
        ),
        (glb(gltf(scenes=[{"nodes": [5]}])), "names nodes"),
    ],
    ids=[
        "short",
        "magic",
        "length",
        "images",
        "extensions-used",
        "extensions-required",
        "uri",
        "extension-object",
        "buffer-past-chunk",
        "view-past-buffer",
        "accessor-past-view",
        "accessor-of-zeros",
        "node-cycle",
        "node-own-child",
        "node-two-parents",
        "scene-node-missing",
    ],
)
def test_a_glb_the_engine_would_not_write_is_refused(data, reason):
    with pytest.raises(PreviewRefused, match=reason):
        _glb_ok(data)


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        (
            gltf(
                accessors=[
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                ]
            ),
            "read more than its binary chunk holds",
        ),
        (gltf(scenes=[{"nodes": [0]}, {"nodes": [0]}]), "more than the one scene"),
        (gltf(meshes=[{"primitives": [{"attributes": {"POSITION": 1}}]}]), "names accessors"),
        (
            gltf(meshes=[{"primitives": [{"attributes": {"POSITION": 0}, "indices": 3}]}]),
            "names accessors",
        ),
        (gltf(meshes=[{"primitives": [{"attributes": {}}]}]), "no attributes"),
        (gltf(nodes=[{"mesh": 4}]), "names meshes"),
        (gltf(meshes=[{}], nodes=[{"mesh": 0}]), "a mesh has no primitives"),
        (
            gltf(accessors=[{"bufferView": 0, "componentType": [], "count": 3, "type": "VEC3"}]),
            "type glTF",
        ),
        (
            gltf(accessors=[{"bufferView": 0, "componentType": 5126, "count": 3, "type": {}}]),
            "type glTF",
        ),
    ],
    ids=[
        "accessors-overlap",
        "two-scenes",
        "attribute-missing",
        "indices-missing",
        "no-attributes",
        "mesh-missing",
        "mesh-without-primitives",
        "unhashable-component",
        "unhashable-type",
    ],
)
def test_a_glb_a_viewer_would_decode_past_its_bytes_or_trip_on_is_refused(document, reason):
    """Refused rather than answered with an error: these are a stranger's bytes."""
    with pytest.raises(PreviewRefused, match=reason):
        _glb_ok(glb(document))


def test_a_glb_whose_json_holds_more_values_than_are_read_is_refused(monkeypatch):
    """A few bytes of `{}` or `0` cost far more parsed than read."""
    document = gltf()
    monkeypatch.setattr(preview_files, "GLB_JSON_MOST_VALUES", values(document))
    _glb_ok(glb(document))

    with pytest.raises(PreviewRefused, match="more than"):
        _glb_ok(glb(gltf(nodes=[{"mesh": 0}, {}])))


def test_a_glb_whose_json_holds_more_arrays_than_are_read_is_refused(monkeypatch):
    """An empty array costs the parse as much as an empty object does."""
    document = gltf()
    monkeypatch.setattr(preview_files, "GLB_JSON_MOST_VALUES", values(document))

    with pytest.raises(PreviewRefused, match="more than"):
        _glb_ok(glb(gltf(asset={"version": "2.0", "extras": [[]]})))


def test_a_glb_whose_json_chunk_is_past_its_cap_is_refused(monkeypatch):
    monkeypatch.setattr(preview_files, "GLB_JSON_MOST_BYTES", 64)

    with pytest.raises(PreviewRefused, match="not a JSON chunk this engine would write"):
        _glb_ok(glb())


def test_a_glb_of_more_nodes_than_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(preview_files, "GLB_MOST_NODES", 2)
    _glb_ok(glb(gltf(nodes=[{"mesh": 0}, {}])))

    with pytest.raises(PreviewRefused, match="3 nodes, more than 2"):
        _glb_ok(glb(gltf(nodes=[{"mesh": 0}, {}, {}])))


def test_a_glb_drawing_more_primitives_than_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(preview_files, "GLB_MOST_DRAWS", 1)
    _glb_ok(glb())

    with pytest.raises(PreviewRefused, match="draws 2 primitives"):
        _glb_ok(glb(gltf(nodes=[{"mesh": 0}, {"mesh": 0}], scenes=[{"nodes": [0, 1]}])))


def test_a_glb_drawing_one_mesh_from_many_nodes_past_the_cap_is_refused(monkeypatch):
    """Each node draws its mesh again, so a few bytes of nodes multiply what is drawn."""
    monkeypatch.setattr(preview_files, "GLB_MOST_DRAWN", 5)
    _glb_ok(glb())

    with pytest.raises(PreviewRefused, match="draws 6 vertices, more than 5"):
        _glb_ok(glb(gltf(nodes=[{"mesh": 0}, {"mesh": 0}], scenes=[{"nodes": [0, 1]}])))


def test_an_indexed_primitive_is_counted_by_its_indices(monkeypatch):
    """Three positions read six times are six vertices drawn."""
    monkeypatch.setattr(preview_files, "GLB_MOST_DRAWN", 5)
    document = gltf(
        buffers=[{"byteLength": 48}],
        bufferViews=[
            {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12, "target": 34963},
        ],
        accessors=[
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        meshes=[{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
    )

    with pytest.raises(PreviewRefused, match="draws 6 vertices, more than 5"):
        _glb_ok(glb(document, binary=bytes(48)))


def test_a_glb_with_anything_after_its_binary_chunk_is_refused():
    data = glb()
    padded = data[:8] + struct.pack("<I", len(data) + 4) + data[12:] + bytes(4)

    with pytest.raises(PreviewRefused, match="one JSON chunk followed by one binary chunk"):
        _glb_ok(padded)


def test_a_still_png_within_the_side_cap_is_served():
    _png_ok(png(preview_files.PNG_MOST_SIDE, 1))


def test_a_png_wider_than_the_side_cap_is_refused():
    with pytest.raises(PreviewRefused, match="4097 by 1 pixels"):
        _png_ok(png(preview_files.PNG_MOST_SIDE + 1, 1))


def test_a_png_of_more_chunks_than_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(preview_files, "PNG_MOST_CHUNKS", 3)
    _png_ok(png())

    with pytest.raises(PreviewRefused, match="more than 3 chunks"):
        _png_ok(png(extra=text_chunk()))


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"GIF89a" + bytes(40), "not a PNG"),
        (png(extra=animation_chunk()), "animated"),
        (png()[:29] + bytes(4) + png()[33:], "damaged"),
        (png() + b"trailing", "after its end"),
        (png()[:-12], "not a whole PNG"),
    ],
    ids=["not-png", "animated", "bad-crc", "trailing", "no-end"],
)
def test_a_png_that_is_not_one_still_picture_is_refused(data, reason):
    with pytest.raises(PreviewRefused, match=reason):
        _png_ok(data)


def test_a_file_past_the_per_file_cap_is_refused():
    check_size(preview_files.PREVIEW_FILE_MOST_BYTES)

    with pytest.raises(PreviewRefused, match="more than the"):
        check_size(preview_files.PREVIEW_FILE_MOST_BYTES + 1)


def test_the_caps_are_the_ones_decided():
    """A change to them is a decision about what a stranger's file may cost a viewer."""
    assert preview_files.PREVIEW_FILE_MOST_BYTES == 64 * 1024 * 1024
    assert preview_files.PREVIEW_VERSION_MOST_BYTES == 256 * 1024 * 1024
    assert preview_files.PNG_MOST_SIDE == 4096
    assert preview_files.PNG_MOST_CHUNKS == 4096
    assert preview_files.GLB_JSON_MOST_BYTES == 2 * 1024 * 1024
    assert preview_files.GLB_JSON_MOST_VALUES == 200_000
    assert preview_files.GLB_MOST_DRAWS == 20_000
    assert preview_files.GLB_MOST_DRAWN == 16 * 1024 * 1024
    assert preview_files.GLB_MOST_NODES == 20_000
