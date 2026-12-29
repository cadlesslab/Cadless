"""A schema-1 item inside a tree: read as a schema-2 item whose body is one solid.

A schema-1 manifest is a ladder of steps, each a whole script, and its last step
builds the item. Inside a tree such an item is opaque: it is placed as a unit and
never opened into members. It is read here as the schema-2 item it amounts to --
its last step's script as the recipe, that script's ``params`` literal as its
declared params, its last step's box as its envelope -- and keyed by the item key
like any other solid item.

Why not the item's content hash, which keys it in the catalog's ledger: a parent
names each member by the item key its document recomputes to, and the content
hash is not one. It also covers the manifest's record of baked files and
``source.json``, so it moves with them; the item key moves only with what the
document holds, the box among it.

The document is read back through :func:`~cadless.catalog.item.item_from_document`,
so a schema-1 item is refused as a member for whatever a schema-2 item is refused
for, and for two things only a schema-1 item can be: a last step that declares
more than one body, since a leaf is one solid, and a domain authored in another
unit than the millimetre, since an item is keyed in millimetres and nothing here
rescales a script.
"""

from __future__ import annotations

from pathlib import Path

from cadless.catalog.domains import get_domain
from cadless.catalog.item import SCHEMA_VERSION, UNITS, ItemV2, item_from_document
from cadless.catalog.manifest import CatalogManifest, load_manifest, step_code_path
from cadless.catalog.rebuild import MOST_SCRIPT_BYTES
from cadless.item_key import ItemKeyError, item_key
from cadless.param_types import literal_types
from cadless.params import extract_params
from cadless.plain_file import open_plain


def opaque_document(house_dir: Path) -> dict:
    """The schema-2 document the schema-1 item in ``house_dir`` reads as, keyed.

    Raises ``ValueError`` naming why where the item cannot be one solid in
    millimetres, where its last script cannot be read or its document keyed,
    where its directory holds no schema-1 manifest, or as
    :func:`~cadless.catalog.manifest.load_manifest` refuses it. The document is
    not checked as an item: a last script with no ``params`` literal reads here
    as declaring no params, and only :func:`opaque_item`, through
    :func:`~cadless.catalog.item.item_from_document`, refuses that and whatever
    else no item may hold.
    """
    house_dir = Path(house_dir)
    manifest = load_manifest(house_dir)
    if not isinstance(manifest, CatalogManifest):
        raise ValueError(f"{manifest.id!r} is already a schema-2 item; it is read as itself")
    last = manifest.steps[-1] if manifest.steps else None
    if last is None:
        raise ValueError(f"{manifest.id!r} has no steps, so no script builds it")
    if last.expected_bodies is not None and last.expected_bodies > 1:
        raise ValueError(
            f"{manifest.id!r} builds {last.expected_bodies} bodies in its last step, and an "
            "item placed in a tree is one solid"
        )
    units = get_domain(manifest.domain).authoring_units
    if units != UNITS:
        raise ValueError(
            f"{manifest.id!r} is authored in {units!r}; an item placed in a tree is keyed "
            f"in {UNITS!r}, and nothing here rescales its script"
        )
    recipe = _script(manifest.id, step_code_path(house_dir.resolve(), last))
    literal = extract_params(recipe)
    types = literal_types(literal)
    untyped = sorted(set(literal) - set(types))
    if untyped:
        raise ValueError(
            f"{manifest.id!r}'s last script gives {untyped} values an item cannot declare "
            "(a bool, an int, a float or a str); a list or a mapping is not keyed"
        )
    document = {
        "schema": SCHEMA_VERSION,
        "id": manifest.id,
        "name": manifest.name,
        "domain": manifest.domain,
        "units": UNITS,
        "params": {name: {"type": types[name], "value": value} for name, value in literal.items()},
        "interface": {
            "envelope": list(last.geometry.bbox) if last.geometry.bbox is not None else None,
            "origin": None,
            "features": [],
            "offers": [],
        },
        "body": {"kind": "solid", "recipe": recipe},
    }
    try:
        document["key"] = item_key(document)
    except ItemKeyError as exc:
        raise ValueError(f"{manifest.id!r} cannot be keyed: {exc}") from exc
    return document


def _script(item_id: str, path: Path) -> str:
    """The script at ``path``, read as text, if it is a plain file of at most
    ``MOST_SCRIPT_BYTES``: the most a kit's opening script may hold, which is the
    longest last script an import keeps.

    Bounded before it is read, since it is parsed three times over and a parse
    holds far more than the text weighs; opened without following a link or
    waiting on a pipe. Refusals name the item and the file's name alone, never
    the path it is read from.
    """
    try:
        with open_plain(path) as held:
            raw = held.read(MOST_SCRIPT_BYTES + 1)
    except OSError:
        raise ValueError(f"{item_id!r}'s last script {path.name} cannot be read") from None
    except ValueError as exc:
        raise ValueError(f"{item_id!r}'s last script cannot be read: {exc}") from None
    if len(raw) > MOST_SCRIPT_BYTES:
        raise ValueError(
            f"{item_id!r}'s last script is longer than {MOST_SCRIPT_BYTES} bytes, the most an "
            "item's code may be"
        )
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{item_id!r}'s last script is not UTF-8 text") from None


def opaque_item(house_dir: Path) -> ItemV2:
    """The schema-1 item in ``house_dir``, read as the schema-2 solid item it amounts to.

    Raises ``ValueError`` as :func:`opaque_document` does, and for whatever
    :func:`~cadless.catalog.item.item_from_document` refuses in the document,
    each with the item's id.
    """
    document = opaque_document(house_dir)
    try:
        return item_from_document(document)
    except ValueError as exc:
        raise ValueError(f"{document['id']!r} cannot be placed in a tree: {exc}") from exc
