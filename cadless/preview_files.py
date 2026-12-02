"""What a file of an unverified preview must be before the engine serves it.

ADR-0011 rule 2: a package's own files are shown only as a preview, after a
format check and under a size cap. They are a stranger's bytes handed to a
browser, so the check accepts only the shape this engine itself writes and
refuses the rest, rather than trying to recognise what is dangerous: a GLB with
no images, no extensions, no animation or morph targets and no external
references, whose accessors read no more than its one binary chunk holds and
whose nodes, draw calls and vertices drawn are bounded by its size, so those a
viewer builds and processes are bounded by the file -- though not the pixels
each triangle covers; a still PNG of bounded sides. The
check itself runs in the API process, so what it parses is bounded as well.
Each check reads from an open file, so the bytes judged are the bytes then
served from it.
"""

from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Iterator
from typing import BinaryIO

#: The most one preview file may be, and the most all of one version's may be
#: together: a view draws one version at a time.
PREVIEW_FILE_MOST_BYTES = 64 * 1024 * 1024
PREVIEW_VERSION_MOST_BYTES = 256 * 1024 * 1024

#: The longest side of a preview picture. A browser decodes a PNG to four bytes
#: a pixel, so the sides, not the file's size, bound what one costs it.
PNG_MOST_SIDE = 4096

#: How much of a GLB's JSON is parsed, in bytes and in objects and numbers
#: read. The parse runs in the API process, and a few bytes each of ``{}``,
#: ``[]`` or ``0`` cost far more parsed than read, so bytes alone do not bound it.
GLB_JSON_MOST_BYTES = 2 * 1024 * 1024
GLB_JSON_MOST_VALUES = 200_000

#: How many nodes a viewer may be asked to build, and how many primitives to
#: draw. Each is an object or a draw call however few bytes describe it.
GLB_MOST_NODES = 20_000
GLB_MOST_DRAWS = 20_000

#: How many vertices a file's draws may ask a viewer to process each frame, an
#: index read counting as one. The accessor bound holds a mesh drawn once to the
#: file's bytes, but every node naming a mesh draws it again, so a few bytes of
#: nodes multiply it. This is what the largest preview file holds as four-byte
#: indices, so drawing one mesh from many nodes buys no more than a larger file
#: would.
GLB_MOST_DRAWN = PREVIEW_FILE_MOST_BYTES // 4

#: And at most one node, one draw and one vertex drawn for each this many of the
#: file's bytes. A view draws every file of a version at once, so a file asking
#: more than its size would leave the version's byte cap bounding nothing of
#: what they cost together.
GLB_BYTES_PER_NODE = 64
GLB_BYTES_PER_DRAW = 128
GLB_BYTES_PER_DRAWN = 4

#: How deep a GLB's nodes may nest. A viewer walks the tree by recursion, once
#: as it loads and again every frame, so a chain deep enough runs out its stack.
GLB_MOST_DEPTH = 64

#: The longest key or string a GLB's JSON may hold. A name or key on a mesh
#: many nodes draw is copied, or joined into another string, once for each.
GLB_MOST_TEXT = 256

#: How many chunks a picture may have. Each costs a read to check, and a
#: picture needs a header, its data and an end.
PNG_MOST_CHUNKS = 4096

_GLB_MAGIC = b"glTF"
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
# Bytes per component, by glTF component type.
_COMPONENT_BYTES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_TYPE_COMPONENTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}
# Top-level arrays the engine never writes. Each is a way to make a viewer
# fetch or decode something other than the geometry in the file, or work every
# frame beyond drawing it.
_ABSENT = (
    "images",
    "textures",
    "samplers",
    "extensionsUsed",
    "extensionsRequired",
    "animations",
    "skins",
)
# Keys refused at any depth: an external reference, an extension object a viewer
# may act on whether or not the file declares it, morph targets and their
# weights, which a viewer blends into every vertex every frame, and extras,
# which a viewer copies onto every object built from what carries them.
_NOWHERE = frozenset({"uri", "extensions", "targets", "weights", "extras"})
# The one primitive mode the engine writes, and the default: a viewer rewrites a
# strip or a fan into a larger list of triangles than its count says.
_TRIANGLES = 4
# The attributes the engine writes. A viewer copies and welds each attribute a
# primitive names, so one accessor named many ways would cost it once a name.
_ATTRIBUTES = frozenset({"POSITION", "NORMAL"})

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Bit depths each PNG colour type allows.
_PNG_DEPTHS = {0: {1, 2, 4, 8, 16}, 2: {8, 16}, 3: {1, 2, 4, 8}, 4: {8, 16}, 6: {8, 16}}


class PreviewRefused(ValueError):
    """A preview file that is not served, and why."""


def check_size(size: int, *, most: int | None = None) -> None:
    most = PREVIEW_FILE_MOST_BYTES if most is None else most
    if size > most:
        raise PreviewRefused(f"it is {size} bytes, more than the {most} a preview file may be")


def check_glb(fh: BinaryIO, size: int) -> None:
    """Refuse a GLB that is not the shape this engine writes."""
    head = fh.read(20)
    if len(head) < 20:
        raise PreviewRefused("it is too short to be a GLB")
    magic, version, length, json_length, json_type = struct.unpack("<4sIIII", head)
    if magic != _GLB_MAGIC or version != 2:
        raise PreviewRefused("it is not a glTF 2 binary file")
    if length != size:
        raise PreviewRefused(f"it says it is {length} bytes and is {size}")
    if json_type != _CHUNK_JSON or json_length > min(GLB_JSON_MOST_BYTES, size - 28):
        raise PreviewRefused("its first chunk is not a JSON chunk this engine would write")
    document = _parse(fh.read(json_length))
    bin_head = fh.read(8)
    if len(bin_head) < 8:
        raise PreviewRefused("it has no binary chunk")
    bin_length, bin_type = struct.unpack("<II", bin_head)
    if bin_type != _CHUNK_BIN or 28 + json_length + bin_length != size:
        raise PreviewRefused("it is not one JSON chunk followed by one binary chunk")
    _check_document(document, bin_length, size)


def _parse(raw: bytes) -> object:
    """The JSON in ``raw``, refused when it holds more values than are read.

    Objects and arrays are counted by their opening brackets before anything is
    parsed, since the parser has no hook for an array; a bracket inside a string
    is counted too, which only ever refuses sooner. Numbers are counted as the
    parse meets them.
    """
    read = raw.count(b"{") + raw.count(b"[")
    if read > GLB_JSON_MOST_VALUES:
        raise PreviewRefused(f"its JSON holds more than {GLB_JSON_MOST_VALUES} values")

    def counted(value):
        nonlocal read
        read += 1
        if read > GLB_JSON_MOST_VALUES:
            raise PreviewRefused(f"its JSON holds more than {GLB_JSON_MOST_VALUES} values")
        return value

    try:
        return json.loads(
            raw,
            parse_int=lambda text: counted(int(text)),
            parse_float=lambda text: counted(float(text)),
        )
    except PreviewRefused:
        raise
    except (ValueError, RecursionError) as exc:
        raise PreviewRefused("its JSON chunk is not JSON") from exc


def _check_document(document: object, bin_length: int, size: int) -> None:
    if not isinstance(document, dict):
        raise PreviewRefused("its JSON is not a glTF document")
    for key in _ABSENT:
        if document.get(key):
            raise PreviewRefused(f"it has {key}, which this engine never writes")
    for text, is_key in _texts(document):
        if len(text) > GLB_MOST_TEXT:
            raise PreviewRefused(
                f"it has a name or key of {len(text)} characters, more than {GLB_MOST_TEXT}"
            )
        if is_key and text in _NOWHERE:
            raise PreviewRefused(f"it has {text!r}, which this engine never writes")
    buffers = _list(document, "buffers")
    if len(buffers) != 1:
        raise PreviewRefused("it does not have exactly one buffer")
    buffer_length = _whole(buffers[0], "byteLength")
    if buffer_length > bin_length:
        raise PreviewRefused("its buffer is longer than its binary chunk")
    views = _list(document, "bufferViews")
    # A viewer copies each view whole, so views laid over the same bytes would
    # cost it more than the buffer holds; the engine lays its views end to end.
    if sum(_whole(view, "byteLength") for view in views) > buffer_length:
        raise PreviewRefused("its buffer views hold more than its buffer")
    for view in views:
        if _whole(view, "buffer") != 0:
            raise PreviewRefused("a buffer view names a buffer it does not have")
        if _whole(view, "byteOffset", 0) + _whole(view, "byteLength") > buffer_length:
            raise PreviewRefused("a buffer view runs past its buffer")
        stride = view.get("byteStride")
        if stride is not None and _whole(view, "byteStride") not in range(4, 253):
            raise PreviewRefused("a buffer view has a stride glTF does not allow")
    accessors = _list(document, "accessors")
    # Each accessor is a separate buffer a viewer decodes, so many reading the
    # same bytes would cost it far more than the file holds.
    if sum(_check_accessor(accessor, views) for accessor in accessors) > bin_length:
        raise PreviewRefused("its accessors read more than its binary chunk holds")
    _check_nodes(document, size)
    _check_draws(document, accessors, size)


def _check_accessor(accessor: dict, views: list) -> int:
    """Refuse an accessor reaching past its view; the bytes it reads otherwise."""
    if "sparse" in accessor or "bufferView" not in accessor:
        # Neither is written by this engine, and an accessor with no view is
        # `count` zeros a viewer allocates whatever the file's size.
        raise PreviewRefused("an accessor is not read from the file's own bytes")
    view_index = _whole(accessor, "bufferView")
    if view_index >= len(views):
        raise PreviewRefused("an accessor names a buffer view it does not have")
    kind, shape = accessor.get("componentType"), accessor.get("type")
    component = _COMPONENT_BYTES.get(kind) if type(kind) is int else None
    components = _TYPE_COMPONENTS.get(shape) if isinstance(shape, str) else None
    count = _whole(accessor, "count")
    if component is None or components is None or count < 1:
        raise PreviewRefused("an accessor has a type glTF does not define")
    view = views[view_index]
    element = component * components
    stride = view.get("byteStride") or element
    # Interleaved, a view is built once for each accessor reading it, each the
    # whole stride long: refused, as the engine writes each attribute apart.
    if stride != element:
        raise PreviewRefused("an accessor reads a buffer view interleaved with others")
    end = _whole(accessor, "byteOffset", 0) + stride * (count - 1) + element
    if end > _whole(view, "byteLength"):
        raise PreviewRefused("an accessor runs past its buffer view")
    return count * element


def _check_nodes(document: dict, size: int) -> None:
    """Nodes form a forest no deeper than :data:`GLB_MOST_DEPTH`: a viewer
    walking a cycle never comes back.

    With no node given two parents, a node no walk down from the roots reaches
    is on a cycle or hangs off one; the walk visits each node at most once.
    """
    nodes = _list(document, "nodes")
    most = _most(GLB_MOST_NODES, size, GLB_BYTES_PER_NODE)
    if len(nodes) > most:
        raise PreviewRefused(f"it has {len(nodes)} nodes, more than {most}")
    children = [_ints(node, "children", len(nodes)) for node in nodes]
    parented: set[int] = set()
    for kids in children:
        for child in kids:
            if child in parented:
                raise PreviewRefused("its nodes are not a tree")
            parented.add(child)
    stack = [(index, 1) for index in range(len(nodes)) if index not in parented]
    reached = 0
    while stack:
        index, depth = stack.pop()
        if depth > GLB_MOST_DEPTH:
            raise PreviewRefused(f"its nodes nest more than {GLB_MOST_DEPTH} deep")
        reached += 1
        stack.extend((child, depth + 1) for child in children[index])
    if reached != len(nodes):
        raise PreviewRefused("its nodes are not a tree")
    scenes = _list(document, "scenes")
    if len(scenes) > 1:
        raise PreviewRefused("it has more than the one scene this engine writes")
    for scene in scenes:
        # A viewer takes a root out and puts it back for each time it is named.
        roots = _ints(scene, "nodes", len(nodes))
        if len(set(roots)) != len(roots):
            raise PreviewRefused("its scene names a node twice")


def _check_draws(document: dict, accessors: list, size: int) -> None:
    """Every primitive reads accessors the file has, and the draws are bounded.

    Both what is drawn and how often: the primitives drawn, and the vertices
    they process, an indexed primitive by its indices or its vertices,
    whichever are more, and any other by its vertices.
    """
    meshes = _list(document, "meshes")
    primitives = []
    vertices = []
    for mesh in meshes:
        drawn = _list(mesh, "primitives")
        if not drawn:
            raise PreviewRefused("a mesh has no primitives, which glTF does not allow")
        primitives.append(len(drawn))
        mesh_vertices = 0
        for primitive in drawn:
            attributes = primitive.get("attributes")
            if not isinstance(attributes, dict) or not attributes:
                raise PreviewRefused("a primitive has no attributes")
            if primitive.get("mode", _TRIANGLES) != _TRIANGLES:
                raise PreviewRefused("a primitive draws other than triangles")
            unwritten = sorted(attributes.keys() - _ATTRIBUTES)
            if unwritten:
                raise PreviewRefused(
                    f"a primitive has attribute {unwritten[0]!r}, which this engine never writes"
                )
            read = [_index(a, len(accessors), "accessors") for a in attributes.values()]
            # Indexed, by its indices or its vertices, whichever are more: a
            # viewer works through every vertex a mesh holds, however few are drawn.
            counted = max(accessors[a]["count"] for a in read)
            if "indices" in primitive:
                indices = _index(primitive["indices"], len(accessors), "accessors")
                counted = max(counted, accessors[indices]["count"])
            mesh_vertices += counted
        vertices.append(mesh_vertices)
    draws = 0
    drawn_vertices = 0
    for node in _list(document, "nodes"):
        if "mesh" in node:
            mesh = _index(node["mesh"], len(meshes), "meshes")
            draws += primitives[mesh]
            drawn_vertices += vertices[mesh]
    most = _most(GLB_MOST_DRAWS, size, GLB_BYTES_PER_DRAW)
    if draws > most:
        raise PreviewRefused(f"it draws {draws} primitives, more than {most}")
    most = _most(GLB_MOST_DRAWN, size, GLB_BYTES_PER_DRAWN)
    if drawn_vertices > most:
        raise PreviewRefused(f"it draws {drawn_vertices} vertices, more than {most}")


def _most(cap: int, size: int, per: int) -> int:
    """``cap``, or one for each ``per`` of a file's ``size`` bytes where that is fewer."""
    return min(cap, size // per)


def _texts(value: object) -> Iterator[tuple[str, bool]]:
    """Every key and string in a parsed JSON value, at every depth, without
    recursion, each with whether it is a key."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, held in item.items():
                yield key, True
                stack.append(held)
        elif isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, str):
            yield item, False


def _list(owner: dict, key: str) -> list:
    value = owner.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise PreviewRefused(f"its {key} is not a list of objects")
    return value


def _whole(owner: object, key: str, default: int | None = None) -> int:
    value = owner.get(key, default) if isinstance(owner, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PreviewRefused(f"its {key} is not a whole number")
    return value


def _ints(owner: dict, key: str, below: int) -> list[int]:
    value = owner.get(key, [])
    if not isinstance(value, list):
        raise PreviewRefused(f"its {key} is not a list")
    return [_index(item, below, "nodes") for item in value]


def _index(value: object, below: int, what: str) -> int:
    if type(value) is not int or not 0 <= value < below:
        raise PreviewRefused(f"it names {what} it does not have")
    return value


def check_png(fh: BinaryIO, size: int) -> None:
    """Refuse a PNG that is not one still picture of bounded sides."""
    if fh.read(8) != _PNG_SIGNATURE:
        raise PreviewRefused("it is not a PNG")
    seen_header = False
    offset = 8
    for _ in range(PNG_MOST_CHUNKS):
        if offset + 12 > size:
            break
        head = fh.read(8)
        length, kind = struct.unpack(">I4s", head)
        if offset + 12 + length > size:
            break
        if not seen_header:
            if kind != b"IHDR" or length != 13:
                raise PreviewRefused("its first chunk is not a PNG header")
            data = fh.read(13)
            if struct.unpack(">I", fh.read(4))[0] != zlib.crc32(kind + data):
                raise PreviewRefused("its header is damaged")
            _check_png_header(data)
            seen_header = True
        elif kind == b"acTL":
            raise PreviewRefused("it is an animated PNG")
        elif kind == b"IEND":
            if offset + 12 + length != size:
                raise PreviewRefused("it has bytes after its end")
            return
        else:
            fh.seek(length + 4, 1)
        offset += 12 + length
    else:
        raise PreviewRefused(f"it has more than {PNG_MOST_CHUNKS} chunks")
    raise PreviewRefused("it is not a whole PNG")


def _check_png_header(data: bytes) -> None:
    width, height, depth, colour, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", data
    )
    if not (0 < width <= PNG_MOST_SIDE and 0 < height <= PNG_MOST_SIDE):
        raise PreviewRefused(
            f"it is {width} by {height} pixels, and a preview picture is at most "
            f"{PNG_MOST_SIDE} on a side"
        )
    if depth not in _PNG_DEPTHS.get(colour, ()) or compression or filtering or interlace > 1:
        raise PreviewRefused("its header describes no picture PNG defines")
