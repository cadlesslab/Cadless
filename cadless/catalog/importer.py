"""Put a received `.cls` into the catalog on this machine.

Imported items do not go where the bundled ones live. That directory ships with
the image and the deployment mounts it read-only — which is right, it is a
product asset, not somewhere downloads accumulate. What someone receives is
their own data, so it lands beside their settings and their store.

The write follows the shape an authored item has, for the same reasons:
probe that the target can be written before unpacking anything, build the item
in a staging directory, and move it into place in one step. `discover_houses`
treats any directory holding a `manifest.json` as an item, so a directory that
is half-written is a catalog item that is half-there.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic_core import PydanticSerializationError

from cadless import binary_stl
from cadless.assembly_motion import MAX_MOTION_BYTES, MOTION_FILE, MOTION_KIND, read_motion
from cadless.catalog import rebuild as _rebuild_caps
from cadless.catalog.domains import get_domain
from cadless.catalog.flatten import MOST_OPENING_SECONDS, Flattened, FlattenRefused, flatten
from cadless.catalog.holders import (
    IMPORTED_DIRNAME as IMPORTED_DIRNAME,  # where the shared received root has always been
)
from cadless.catalog.holders import (
    SHARED,
    claim_root,
    is_received,
    principals_root,
    received_root,
    received_roots_seen_by,
)
from cadless.catalog.item import ItemV2, SolidBody, item_from_document
from cadless.catalog.manifest import (
    MIN_DRAWN_PARTS,
    NOT_OPENABLE,
    CatalogManifest,
    CatalogStep,
    StepGeometry,
    StepPlacement,
    check_motions,
    discover_houses,
    load_manifest,
    read_source_json,
    step_code_path,
)
from cadless.catalog.origins import (
    ENGINE_PROVENANCE_KEYS,
    ItemOrigin,
    origin_of,
)
from cadless.catalog.origins import (
    recorded_text as _recorded_text,
)
from cadless.catalog.pack import (
    CLOSURE_FORMAT,
    DIGEST_EXCLUDED,
    FORMAT_ONE,
    ITEM_DOCUMENT,
    ITEM_RECIPE,
    KEY_SHAPE,
    MANIFEST_KEY,
    MAX_CLOSURE_ITEMS,
    MAX_UNCOMPRESSED_BYTES,
    META_NAME,
    ClosureItem,
    ClsError,
    ClsPackage,
    PackError,
    StepRefusal,
    document_bytes,
    read_cls,
    read_document,
    verify_steps,
    zipped,
)
from cadless.catalog.rebuild import (
    IMPORT_BUDGET_SECS,
    Rebuilder,
    RebuildRefused,
    RebuildUnavailable,
    RebuiltStep,
    rebuild_steps,
    refuse_past_code_cap,
    refuse_past_package_code_cap,
    refuse_past_step_cap,
    require_builder,
)
from cadless.catalog.resolvers import item_resolver
from cadless.catalog.signing import SIGNATURE_NAME, Accepted, SignatureRefused, accepted
from cadless.catalog.thumbnail import (
    DRAWN_MOST_SECONDS,
    DRAWN_MOST_TRIANGLES,
    render_item_thumbnail,
)
from cadless.config import Settings, settings
from cadless.held_files import create, held_dir, open_to_append, write_new
from cadless.identity import LOCAL
from cadless.item_key import ItemKeyError, typed_params
from cadless.plain_file import open_plain
from cadless.server_paths import told_logged
from cadless.signer_keys import fingerprint

# Where this machine's side of a failed import goes. Nothing signs in to import
# a package, so every word of a refusal is public — and the paths under the data
# directory are the part of one that only helps whoever is already inside. What
# failed and where is written here; what the caller is told is the rest.
logger = logging.getLogger(__name__)

# Where a format-2 import keeps each item it received, under its key.
ITEM_STORE_DIRNAME = "imported-items"
# The most bytes one item's document may hold. A document is parsed whole, and a
# members body lists every placement; this is far past any tree a person builds
# and bounds what one parse costs.
MOST_ITEM_DOCUMENT_BYTES = 1024 * 1024
# The most items, and the most bytes, the format-2 store keeps, whoever holds
# them: the store's own bound, under each source's quota.
MOST_STORED_ITEMS = 10_000
MOST_STORED_BYTES = 1024 * 1024 * 1024
# How many times an import tries to place one item before it reports the store as
# unwritable: each try places it, finds it placed, or clears what is in the way,
# so only a store changed under it as fast as it reads it runs out.
MOST_PLACE_ATTEMPTS = 8

# The largest rebuilt mesh an import reads to draw a picture of: a binary STL
# of as many triangles as a drawing may hold. It is read in this process, and
# written by a stranger's code; past this the item is kept without a picture.
DRAWN_MOST_BYTES = binary_stl.length_of(DRAWN_MOST_TRIANGLES)
# Long enough for any id a person would write, short enough that the directory
# it names is one every filesystem can hold.
MAX_ITEM_ID_LENGTH = 128


#: The characters an item's id may not hold, by code point, both ends in. Named
#: here rather than read from the interpreter's table of characters, which
#: grows with each Unicode release: the same id is taken or refused whichever
#: interpreter reads it. A character no release has assigned yet is not here.
_UNSEEN_IN_AN_ID = (
    (0x0000, 0x001F),  # the controls
    (0x007F, 0x00A0),  # delete, the second controls and the no-break space
    (0x00AD, 0x00AD),  # the soft hyphen
    (0x061C, 0x061C),  # the Arabic letter mark
    (0x1680, 0x1680),  # the Ogham space
    (0x180E, 0x180E),  # the Mongolian vowel separator
    (0x2000, 0x200B),  # the spaces of a width, and of none
    (0x200E, 0x200F),  # the direction marks
    (0x2028, 0x202F),  # the line and paragraph separators, the direction overrides
    (0x205F, 0x206F),  # the mathematical space, the invisible operators, the isolates
    (0x3000, 0x3000),  # the ideographic space
    (0xD800, 0xF8FF),  # the surrogates and the private use area
    (0xFDD0, 0xFDEF),  # not characters
    (0xFEFF, 0xFEFF),  # the byte order mark
    (0xFFF0, 0xFFFB),  # the interlinear annotation marks and what stands before them
    (0xFFFE, 0xFFFF),  # not characters
    (0x1BCA0, 0x1BCA3),  # the shorthand format controls
    (0x1D173, 0x1D17A),  # the musical format controls
    (0xE0000, 0xE007F),  # the tags
    (0xF0000, 0x10FFFF),  # the private use planes
)
#: U+200C and U+200D, which join or part the letters either side and show as
#: nothing themselves: Persian is written with the first inside its words, and
#: one emoji of several with the second between them.
_JOINERS = "\u200c\u200d"


def unseen_in_id(item_id: str) -> str | None:
    """What ``item_id`` holds that cannot be seen where it is shown, or ``None``.

    A plain space at either end; any character in :data:`_UNSEEN_IN_AN_ID`,
    which are the controls, the spaces other than the plain one, the line and
    paragraph separators, the marks and overrides of direction, the invisible
    operators, the tags, the surrogates, private use and what is no character;
    the last two code points of every plane, which are no characters either;
    and a joiner (U+200C, U+200D) anywhere but between two characters that are
    neither ASCII nor joiners. An id is shown in a list, compared by eye and
    written into a path's name, and two ids that differ only by these read as
    one. A joiner inside a word of a script that is written with one is left,
    and so is a plain space inside an id: ids written before this was asked
    may hold one.
    """
    if item_id != item_id.strip(" "):
        return "a space at its start or its end"
    for at, char in enumerate(item_id):
        point = ord(char)
        if point & 0xFFFE == 0xFFFE or any(low <= point <= high for low, high in _UNSEEN_IN_AN_ID):
            return f"the character U+{point:04X}"
        if char in _JOINERS:
            beside = item_id[max(at - 1, 0) : at] + item_id[at + 1 : at + 2]
            if len(beside) < 2 or any(other.isascii() or other in _JOINERS for other in beside):
                return f"the character U+{point:04X} where it joins no letters of a word"
    return None


# What this module names what it makes under the staging root: an import being
# built, an item being removed, an item set aside while its replacement is
# placed, and one of those that could not be put back. A start removes leftovers
# of the first two by these names and touches nothing else there: the last two
# can be the only copy of an item.
STAGED_PREFIX = "importing-"
REMOVING_PREFIX = "removing-"
REPLACED_PREFIX = "replaced-"
UNRESTORED_PREFIX = "unrestored-"
# How long a leftover under the staging root must have stood before a start
# removes it, where it is not a kit's (`leftover_age`). More than one api
# process can share the data directory, so a start can find another process's
# import still being built there. A staged import is held for its rebuild, which
# `IMPORT_BUDGET_SECS` bounds give or take one step, and moments of writing;
# this is set well past that, and far sooner than a leftover that can hold a
# whole rebuild is worth keeping.
LEFTOVER_AGE_SECS = 4 * IMPORT_BUDGET_SECS
# What the directory a kit is rebuilt into is named by, under the staging root.
KIT_PREFIX = STAGED_PREFIX + "kit-"


def leftover_age(name: str) -> float:
    """How long the leftover ``name`` under the staging root must have stood before a
    start removes it.

    A kit's directory stands for the whole of its rebuild, which the kit's
    budget bounds, and then for the import any staged package has; so it is
    that much older before it can be no import still running. Not left to its
    being written to meanwhile: a directory's time moves only when a file is
    put in it or taken out, and one leaf can take as long as its clock.
    """
    if name.startswith(KIT_PREFIX):
        return settings.import_kit_budget_secs + LEFTOVER_AGE_SECS
    return LEFTOVER_AGE_SECS


_DIR_NAME_SHAPE = re.compile(r"[^a-z0-9]+")


# The key of ``source.json`` naming the principal who placed a received item:
# the one who may replace it. One of this engine's own keys, so an arrival can
# never record it for them.
INSTALLED_BY = "installed_by"


def installer_of(item_dir: Path) -> str | None:
    """The key of the principal who placed the received item in ``item_dir``, or
    ``None`` where its ``source.json`` names nobody (an item placed before
    installers were recorded) or cannot be read."""
    source = read_source_json(item_dir)
    installer = source.get(INSTALLED_BY) if source is not None else None
    return installer if isinstance(installer, str) and installer else None


def may_change(caller: str, item_dir: Path) -> bool:
    """Whether the principal keyed ``caller`` may replace or remove the received
    item in ``item_dir``: only whoever placed it may.

    An item that names nobody was placed before installers were recorded, and
    is changed only by this machine's own user. A build's resolver can never
    answer with that principal (:func:`cadless.identity.check_principal`), so
    on a build serving several people nobody changes such an item, while the
    single user of an unhosted build, who placed it, still can.
    """
    installer = installer_of(item_dir)
    return installer == caller if installer is not None else caller == LOCAL.key


#: What opens the directory name of an id that folds to none, and how many hex
#: digits of the id's digest follow it.
_UNFOLDED, _UNFOLDED_HEX = "id-", 16


def _dir_name(item_id: str) -> str:
    """The directory an import of ``item_id`` lands in, empty when the id has none.

    The id's ASCII letters and digits, lowered, with every run of anything else
    a hyphen. An id whose letters and digits are all of another script folds
    to nothing that way; it is named by a digest of the id instead, which is
    as fixed for the id as its fold would be. So an id written in one script
    alone has a directory, and every id that had one keeps the one it had.
    Empty for an id with no letter or digit of any script.
    """
    folded = _DIR_NAME_SHAPE.sub("-", item_id.lower()).strip("-")
    if folded or not any(character.isalnum() for character in item_id):
        return folded
    return _UNFOLDED + hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:_UNFOLDED_HEX]


# How a provenance sentence opens, for an arrival that writes one. The prefix
# and the reader that matches it are the whole contract between the code that
# fetches and the code that decides where an item came from — so they belong to
# whichever build implements that arrival, not here. See
# ``cadless.catalog.origins``.
# The note ends with the digest, so a reader anchors its match there: a content
# version is free text and could otherwise offer a digest of its own earlier in
# the same line.
NOTE_DIGEST = re.compile(r"digest ([0-9a-f]{64})\s*\Z")


#: What gates a package's steps: every step refused, with why, or nothing.
Verifier = Callable[[ClsPackage], Sequence[StepRefusal]]


class CatalogImportError(RuntimeError):
    """The package will not be written: something about it or the target is wrong."""


class CatalogImportConflict(CatalogImportError):
    """Something already here answers to this package's id.

    ``occupant`` is the id of the thing in the way, which is not always the id
    of the package that met it: the directory a package would land in is a lossy
    fold of its id, so `My Part` can collide with an item called `my-part`. A
    caller offering to replace what is there has to name what is there, and
    reading it back out of the message is not a contract worth having.
    """

    def __init__(self, message: str, *, occupant: str) -> None:
        super().__init__(message)
        self.occupant = occupant


@dataclass(frozen=True)
class Occupation:
    """One thing standing where a package would go.

    ``where`` is the directory it sits in, or ``None`` when the store names an
    id nothing on disk claims — a project left behind by an item that is gone,
    which is a record to tidy rather than something in the way.

    Where it sits, not what it is called, decides whether it may be cleared: a
    bundled sample and a received item can answer to the same name, and only one
    of them is this app's to remove.
    """

    occupant: str
    where: Path | None
    message: str

    def is_bundled(self) -> bool:
        """Whether this ships with the image, and so is not ours to take away.

        Only a directory outside the received root counts. Nowhere on disk at
        all is not evidence of anything — an id the store holds and no directory
        claims is a stale record, and refusing on it would leave that record
        blocking every future import of the name with no way to clear it.
        """
        return self.where is not None and not is_received(self.where)


class CatalogImportUnavailable(CatalogImportError):
    """The catalog on this machine cannot be written.

    Kept apart from the rest because it says nothing about the package. A
    deployment that mounted its data directory read-only is not a file anyone
    can fix by editing it, and reporting it as one sends its owner looking for
    a fault that is not there.
    """


class CatalogImportTooLarge(CatalogImportError):
    """The package asks for more rebuilding than one import is given."""


class CatalogImportNoBuilder(CatalogImportError):
    """Nothing can rebuild the package's steps: this engine has no build worker,
    or none could take the build now.

    Like :class:`CatalogImportUnavailable`, it says nothing about the package;
    where a worker was only busy, unlike it, trying again later can succeed, and
    ``transient`` says which.
    """

    def __init__(self, message: str, *, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


@dataclass(frozen=True)
class ImportResult:
    item_dir: Path
    package: ClsPackage
    # The manifest as checked and written — not `package.manifest`, which is the
    # document as it arrived and is not what anything downstream should quote.
    manifest: CatalogManifest


def imported_catalog_root() -> Path:
    """Where the shared received catalog lives — user data, beside the settings
    and store."""
    return received_root(SHARED)


def imported_domain_dir(domain: str, *, holder: str) -> Path:
    # Imported lazily, matching how config resolves the bundled equivalent.
    from cadless.catalog.domains import get_domain

    return received_root(holder) / get_domain(domain).content_dir


def _received_items(unread: list[Path] | None = None, *, holder: str) -> Iterator[tuple[str, Path]]:
    """``holder``'s received items (:func:`_received_items_under`)."""
    return _received_items_under(received_root(holder), unread)


def received_items_of(holder: str) -> list[tuple[str, Path]]:
    """``holder``'s received items, each id and its directory."""
    return list(_received_items(holder=holder))


def _received_items_under(
    root: Path, unread: list[Path] | None = None
) -> Iterator[tuple[str, Path]]:
    """Received items, minus any directory that leaves the root it was found in.

    Removing an item deletes the directory yielded here, so this is where the
    containment check belongs. No import can put a link under the received root
    — `_write_entries` writes each entry with ``write_bytes`` rather than
    extracting the archive, so an entry naming a link becomes a file of that
    name — but keeping the check beside the deletion means a later change to the
    write path cannot quietly widen what `rmtree` reaches.

    `_reject_taken` deliberately does not come through here. A linked directory
    is still an item an import would collide with, and skipping it there would
    let a package take over the bundled sample it points at.
    """
    if not root.exists():
        return
    resolved_root = root.resolve()
    for item_id, item_dir in _items_under(root, unread):
        if item_dir.is_symlink() or not item_dir.resolve().is_relative_to(resolved_root):
            continue
        yield item_id, item_dir


def imported_item_dir(item_id: str, *, holder: str) -> Path | None:
    """Where ``holder``'s received item lives, or ``None`` if this id is not one of
    theirs.

    Which root a directory sits under is the whole answer to whether an item can
    be removed. A bundled item is a product asset the deployment mounts
    read-only, and clearing one would last only until the next load walked that
    root again — so an id found anywhere but here is not a candidate.

    Read off the manifest rather than reconstructed from the id: the directory
    name is a lossy fold of the id, and the manifest is what `discover_houses`
    and the ledger agree on.

    Only ``holder``'s own root: a principal sees the shared catalogue, but what
    is in it is not theirs to remove.
    """
    for existing, item_dir in _received_items(holder=holder):
        if existing == item_id:
            return item_dir
    return None


def _received_dir_seen_by(item_id: str, holder: str) -> Path | None:
    """Where the received item of this id that ``holder`` sees lives, its own
    copy first, or ``None``."""
    for root in received_roots_seen_by(holder):
        for existing, item_dir in _received_items_under(root):
            if existing == item_id:
                return item_dir
    return None


@dataclass(frozen=True)
class RootScan:
    """What one walk of a catalog root found, and how much of it the walk saw.

    Two things can make an id missing from ``ids`` without the id being missing
    from the disk, and they fail differently enough to be recorded separately.

    ``complete`` is false when something refused to be read — a root that could
    not be listed, a domain directory that could not be walked, a manifest that
    could not be opened. Each is an error the walk stepped over, and an id
    absent because of one has not been shown to be absent.

    ``present`` is false when the root itself is not there. Nothing failed, and
    that is exactly the difficulty: a machine that never had this root and one
    whose volume did not come back up look the same from here. Whether an empty
    answer may be acted on therefore depends on which root it is, which is why
    this is reported rather than folded into ``complete``.
    """

    ids: frozenset[str]
    complete: bool
    present: bool

    def claims(self, item_id: str) -> bool:
        return item_id in self.ids


def scan_root(root: Path) -> RootScan:
    """Walk one catalog root, reporting what it holds and how much of it was seen."""
    unread: list[Path] = []
    ids = {item_id for item_id, _ in _items_under(root, unread)}
    return RootScan(ids=frozenset(ids), complete=not unread, present=Path(root).exists())


def scan_startup_catalog() -> RootScan:
    """The catalog root this app loads at startup, walked.

    The other half of `imported_item_dir`. That one answers None for an item in
    here and for an id nothing on disk claims at all, and those two are opposite
    answers to "may this be cleared": what is in here comes back at the next
    start, the other one is a record with nothing left to describe. Removing the
    first would undo itself; refusing on the second leaves it blocking every
    future import of that name.
    """
    return scan_root(settings.catalog_root)


def unclaimed_places_of(item_id: str, *, holder: str) -> list[Path]:
    """``holder``'s received directories standing where this id would go and
    claiming no id (:func:`_unclaimed_places_under`)."""
    return _unclaimed_places_under(received_root(holder), item_id)


def _unclaimed_places_under(root: Path, item_id: str) -> list[Path]:
    """Received directories under ``root`` standing where this id would go and
    claiming no id.

    An import lands an item in a directory named by a fold of its id, and it
    refuses when something is already there — by id *or* by directory. So an id
    can be absent from every walk while a directory of ours still holds its
    place: one whose manifest is not valid json, or one with no manifest at all.
    Clearing the record without this would answer "you can receive it again" and
    be wrong, which is the dead end the clear exists to end.

    Only a directory that claims no id of its own. One that claims another id is
    that item — ids fold onto directory names lossily, so `My Part` and `my-part`
    share a directory — and it is not this removal's to take.

    Every domain, not the first one that answers: a folded name can be free in
    one domain's directory and taken in another, and leaving the second behind
    would keep the promise false for exactly the item being received back.

    Containment is checked here for the same reason `_received_items` checks it:
    what this returns gets deleted. A directory whose manifest could not be
    *read* is not returned either — this function's answer is "claims no id",
    and a file that would not open has not said what it claims.
    """
    # Imported here rather than at module scope, matching `imported_domain_dir`
    # below it: the registry reads config, and config reads this module.
    from cadless.catalog.domains import all_domains

    name = _dir_name(item_id)
    if not name:
        return []
    if not root.exists():
        return []
    resolved_root = root.resolve()
    places: list[Path] = []
    for domain in all_domains():
        try:
            candidate = root / domain.content_dir / name
            if not candidate.is_dir() or candidate.is_symlink():
                continue
            if not candidate.resolve().is_relative_to(resolved_root):
                continue
        except OSError:
            logger.exception("catalog directory could not be examined: %s", name)
            continue
        unread: list[Path] = []
        if _manifest_id(candidate, unread) is None and not unread:
            places.append(candidate)
    return places


def was_rebuilt(source: object, manifest: object, trusted: Mapping[str, str]) -> bool:
    """Whether a ``source.json`` record says the import rebuilt every step of
    the item ``manifest`` describes, or took every one on the signature of a
    signer ``trusted`` still names with the same key.

    Only an import writes ``rebuilt`` or ``signed``, and an arrival cannot (both
    are among the engine's own provenance keys), so a record with neither is an
    item imported before imports were rebuilt: its files are the package's own.
    The record names each step it vouches for, and is taken only when those are
    the manifest's steps, in order: a record covering fewer steps leaves the rest
    unaccounted for, so it vouches for none of them. A signer withdrawn from
    ``trusted``, or whose key there is another than the one recorded, vouches
    for nothing it signed, so the signed item itself is a preview again until
    it is imported again and rebuilt: a key replaced because it leaked must
    take what it signed with it. Copies and branches already made from such an
    item are not recalled by this; the operator retires those.
    """
    vouched = None
    if isinstance(source, Mapping):
        vouched = source.get("rebuilt")
        signed = source.get("signed")
        if vouched is None and _still_trusted(signed, trusted):
            vouched = signed
    record = vouched.get("steps") if isinstance(vouched, Mapping) else None
    steps = manifest.get("steps") if isinstance(manifest, Mapping) else None
    if not isinstance(record, list) or not isinstance(steps, list) or not steps:
        return False
    return _indices(record) == _indices(steps)


def _still_trusted(signed: object, trusted: Mapping[str, str]) -> bool:
    """Whether a ``signed`` record's signer is in ``trusted`` with the key it
    records."""
    if not isinstance(signed, Mapping) or not isinstance(signed.get("signer"), str):
        return False
    key = trusted.get(signed["signer"])
    if not isinstance(key, str):
        return False
    try:
        return signed.get("key_sha256") == fingerprint(key)
    except ValueError:
        return False


def _indices(steps: list) -> list[object]:
    return [step.get("index") if isinstance(step, Mapping) else None for step in steps]


def _manifest_document(item_dir: Path) -> object:
    """The item's manifest as written, or ``None`` when it cannot be read as JSON."""
    try:
        return json.loads((item_dir / "manifest.json").read_text())
    except (OSError, ValueError):
        return None


#: How long after a directory last changed its time may key a remembered walk.
#: A directory's time moves in ticks, so a change in the same tick as the walk
#: that was remembered would leave its time as it was; a walk of a directory
#: changed this recently is made again instead of remembered. Measured against
#: this host's clock, which is the one a local filesystem stamps a directory
#: with: a filesystem whose clock runs behind it narrows the window by as much.
_WALK_SETTLE_NS = 2_000_000_000


def _root_mark(root: Path) -> tuple | None:
    """What adding, removing or replacing an item under ``root`` changes.

    An item is placed or removed by renaming or deleting its whole directory,
    which moves its domain directory's time; a domain is added or removed the
    same way under the root. ``None`` when the mark cannot be read, or when a
    directory changed too recently for its time to show the next change.
    """
    try:
        top = root.stat()
    except FileNotFoundError:
        return (str(root),)
    except OSError:
        return None
    marks = [(str(root), top.st_ino, top.st_mtime_ns)]
    try:
        with os.scandir(root) as entries:
            for entry in entries:
                if entry.is_dir():
                    held = entry.stat()
                    marks.append((entry.name, held.st_ino, held.st_mtime_ns))
    except OSError:
        return None
    if time.time_ns() - max(mark[2] for mark in marks) < _WALK_SETTLE_NS:
        return None
    return tuple(sorted(marks))


@dataclass(frozen=True)
class _ReceivedWalk:
    """One walk of the received root: each id's directory, and what it could not read."""

    items: dict[str, Path]
    unread: tuple[Path, ...]

    @property
    def complete(self) -> bool:
        return not self.unread


def _received_walk(root: Path) -> _ReceivedWalk:
    unread: list[Path] = []
    items: dict[str, Path] = {}
    for item_id, item_dir in _received_items_under(root, unread):
        items.setdefault(item_id, item_dir)
    return _ReceivedWalk(items=items, unread=tuple(unread))


_remembered: dict[str, tuple[tuple, _ReceivedWalk | RootScan]] = {}


def _remember[W: (_ReceivedWalk, RootScan)](root: Path, walk: Callable[[Path], W]) -> W:
    """``walk(root)``, or what it answered while ``root`` was marked as it is now.

    Only a walk that read everything is remembered: one that could not read a
    directory gave the fail-closed answer, and remembering it would keep that
    answer after the directory could be read again.

    What is remembered is which directory claims which id; whether an item was
    rebuilt is read from its own files on every ask. A manifest written into a
    directory already there, or rewritten in place to claim another id, is
    therefore not seen until a directory is added, removed or renamed. Under
    the received root that costs nothing a fresh walk would not: whatever can
    write a manifest there can as well write the record the answer is read
    from. Under the bundled root there is no record to read, and an id a
    rewritten manifest newly claims is answered as a preview until then.
    """
    mark = _root_mark(root)
    key = f"{walk.__name__}:{root}"
    held = _remembered.get(key)
    if mark is not None and held is not None and held[0] == mark:
        return held[1]
    answer = walk(root)
    if mark is not None and answer.complete:
        _remembered[key] = (mark, answer)
    return answer


def preview_items(item_ids: Iterable[str], *, holder: str) -> frozenset[str]:
    """Which of these catalog ids, as ``holder`` sees them, may be shown only as an
    unverified preview.

    ADR-0011 rule 2: a package's own files are served only as a preview until
    the engine has rebuilt them or a trusted signer's signature stood in for the
    rebuild. Every import now does one or the other, so what is left is a
    received item imported before that, whose provenance has neither ``rebuilt``
    nor ``signed``.

    The answer fails closed. A received copy wins over a bundled one of the same
    id, as it does when both are loaded, so an id is taken for bundled only once
    the received root has been shown not to hold it: a directory that could not
    be read may be it, if it is the directory an import of this id lands in or
    one that could hold any id, and so may one standing there that claims no id.
    An id that neither root can be shown to hold has nothing to vouch for the
    files loaded under it.

    The received roots ``holder`` sees are asked in turn, its own first, as
    their copies win when loaded; an id one of them could not be shown not to
    hold is decided there, as a preview, and not handed on to the next.

    One walk of each root for the whole batch, so a listing asks once, and the
    walk is remembered until a root's items change (`_remember`), so asking for
    every file a view draws does not read every manifest each time.
    """
    wanted = set(item_ids)
    if not wanted:
        return frozenset()
    previews: set[str] = set()
    for root in received_roots_seen_by(holder):
        received = _remember(root, _received_walk)
        for item_id in wanted & received.items.keys():
            item_dir = received.items[item_id]
            source = read_source_json(item_dir)
            # TECH-DEBT: copies made from a signed item are not recalled when its
            # signer's key is withdrawn / record the vouching key on a copy's
            # versions and re-check it
            if not was_rebuilt(source, _manifest_document(item_dir), settings.trusted_signers):
                previews.add(item_id)
        wanted -= received.items.keys()
        # An unread path two levels down is one item's directory; anything higher
        # is a root or a domain that could have held any id.
        unread_items = {path.name for path in received.unread if path.parent.parent == root}
        blind = any(path.parent.parent != root for path in received.unread)
        unknown = {
            item_id
            for item_id in wanted
            if blind or _dir_name(item_id) in unread_items or _unclaimed_places_under(root, item_id)
        }
        previews |= unknown
        wanted -= unknown
        if not wanted:
            return frozenset(previews)
    startup = _remember(settings.catalog_root, scan_root)
    previews |= {item_id for item_id in wanted if not startup.claims(item_id)}
    return frozenset(previews)


def received_origins(unread: list[Path] | None = None, *, holder: str) -> dict[str, ItemOrigin]:
    """Every received item ``holder`` sees, its id and where it came from, in one
    walk of each root it sees.

    The same walk that answers whether an item can be removed, reading one more
    small file per item while it is there. A listing needs both answers at once
    and this is what keeps that to a single pass over the root.

    ``unread`` collects what the walk could not read, so a caller can tell an id
    this root does not hold from one it failed to look for (`RootScan` above
    says why that matters). Callers that only browse can ignore it.

    Where the holder's own root and the shared one both hold an id, its own
    copy answers, as it does when both are loaded.
    """
    origins: dict[str, ItemOrigin] = {}
    for root in reversed(received_roots_seen_by(holder)):
        origins.update(origins_under(root, unread))
    return origins


def origins_under(root: Path, unread: list[Path] | None = None) -> dict[str, ItemOrigin]:
    """Every received item under the one received ``root``, its id and where it
    came from; ``unread`` as :func:`received_origins` takes it."""
    return {
        item_id: origin_of(read_source_json(item_dir))
        for item_id, item_dir in _received_items_under(root, unread)
    }


def import_package(
    package: ClsPackage,
    *,
    origin: str,
    already_loaded: Collection[str] = (),
    recorded: Mapping[str, Any] | None = None,
    rebuild: Rebuilder | None = None,
    config: Settings | None = None,
    installed_by: str | None = None,
    motion: bytes | None = None,
    verify: Verifier | None = None,
    holder: str = SHARED,
) -> ImportResult:
    """Write a package into the catalog, or refuse to: :func:`stage_package`,
    then :func:`place_staged`.

    Every step's code is rebuilt, and the item keeps what the rebuild wrote and
    measured in place of the files and sizes the package carries (ADR-0011 rule
    2), unless a signer ``config`` trusts signed the package, in which case its
    part files and sizes are kept as signed (:mod:`cadless.catalog.signing`).
    ``rebuild`` and ``config`` reach :func:`rebuild_steps` as its
    ``rebuild`` and ``settings``; left out, the steps go to the build worker
    this engine is configured with, and an engine with none refuses the import
    with :class:`CatalogImportNoBuilder`.

    ``origin`` is where it came from, in words — an address it was fetched from
    or a description of the file. It is recorded rather than inferred: an
    imported item's provenance is the import, not whatever the package says
    about how it was originally authored.

    ``recorded`` is the same fact in the terms of whatever arrival brought it,
    keyed by that arrival's origin (``{"depot": {...}}``), and only an arrival
    that has such terms passes one: the ids to ask that source about this copy
    later. The sentence above is for a person to read and cannot be matched
    against a listing. Absent for a package handed over directly, and left out
    of the record entirely rather than written empty — an empty reference is a
    claim to a listing this item has none of.

    This engine never reads those keys back. The origin that wrote one is the
    one that recognises it (``cadless.catalog.origins``), which is what lets an
    arrival this build does not implement still record everything it needs.

    ``already_loaded`` is every catalog id the store holds a project for. It is
    passed in because this module does not reach the store — and it is asked for
    at all because what is loaded, not what is on disk, is what decides a
    takeover: a directory can be removed without the item being cleared, leaving
    a project that still answers to that id. A caller that can ask the store and
    does not pass the answer is offering to have somebody's project deleted.

    ``installed_by`` is the key of the principal placing it, recorded in its
    ``source.json`` so that only they may replace it later; left out, nobody is
    recorded, and only this machine's own user may.

    ``motion`` is the motion a closure's opening authored (:class:`ClosureOpening`),
    kept for its one step in place of the motion the rebuild measured.

    ``verify`` is what gates the steps' code: :func:`~cadless.catalog.pack.verify_steps`,
    here, unless given. A caller that has the gate run in a process of its own
    (:mod:`cadless.catalog.confined`) passes what answers with that verdict.
    """
    staged = stage_package(
        package,
        origin=origin,
        recorded=recorded,
        already_loaded=already_loaded,
        rebuild=rebuild,
        config=config,
        installed_by=installed_by,
        holder=holder,
        motion=motion,
        verify=verify,
    )
    try:
        return place_staged(staged, already_loaded=already_loaded)
    finally:
        discard_staged(staged)


@dataclass(frozen=True)
class StagedImport:
    """A package checked and rebuilt, or taken on a trusted signature, into a
    directory of its own, not yet in the catalog.

    Placing it is all that is left, and it is the one step a replacement repeats
    after making room. Everything that can refuse the package for what it
    carries has run by then, so nothing is removed to make room for a package
    that is then refused for itself; only the placing itself can still fail.
    """

    staging: Path
    item_dir: Path
    package: ClsPackage
    manifest: CatalogManifest
    holder: str


def stage_package(
    package: ClsPackage,
    *,
    origin: str,
    recorded: Mapping[str, Any] | None = None,
    already_loaded: Collection[str] | None = None,
    rebuild: Rebuilder | None = None,
    config: Settings | None = None,
    installed_by: str | None = None,
    motion: bytes | None = None,
    verify: Verifier | None = None,
    holder: str,
) -> StagedImport:
    """Check a package and rebuild it, or take it on a trusted signature, into a
    staging directory, or refuse it and leave nothing behind.

    The arguments are :func:`import_package`'s. ``already_loaded``, given, also
    refuses a package whose id is taken, before anything is built; a caller that
    may replace what is there leaves it out and learns of the conflict from
    :func:`place_staged`. ``holder`` is whose received catalogue it is placed in,
    and what it is refused by is what that holder sees.
    """
    manifest, item_dir, signed = _checked(
        package, recorded, already_loaded, rebuild, config, verify or verify_steps, holder
    )
    staging = Path(tempfile.mkdtemp(dir=_staging_root(), prefix=STAGED_PREFIX))
    try:
        manifest = _staged(
            package,
            manifest,
            staging,
            origin,
            recorded,
            rebuild,
            config,
            signed,
            installed_by,
            motion,
        )
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return StagedImport(
        staging=staging, item_dir=item_dir, package=package, manifest=manifest, holder=holder
    )


def check_package(
    package: ClsPackage,
    *,
    recorded: Mapping[str, Any] | None = None,
    already_loaded: Collection[str] | None = None,
    rebuild: Rebuilder | None = None,
    config: Settings | None = None,
    verify: Verifier | None = None,
    holder: str,
) -> None:
    """Make every refusal :func:`stage_package` makes before it builds anything,
    and write nothing of the package: at most the caller's received catalogue
    and the directory the item would go in are made, empty, to find out they
    can be written. The arguments are :func:`stage_package`'s.

    For a caller that answers at once and stages later: everything a package
    can be refused for without its rebuild is refused here, in the time it
    takes to read the manifest and parse the code, rather than at the end of a
    job its sender is waiting on. Staging checks it all again, since what is
    loaded can change in between; a pass here is not a claim on the id.
    """
    _checked(package, recorded, already_loaded, rebuild, config, verify or verify_steps, holder)


def check_unread(
    package: ClsPackage,
    *,
    recorded: Mapping[str, Any] | None = None,
    already_loaded: Collection[str] | None = None,
    rebuild: Rebuilder | None = None,
    config: Settings | None = None,
    holder: str,
) -> None:
    """Make every refusal :func:`check_package` makes without reading a line of the
    package's code, and write nothing of the package, as it does.

    For a caller that answers before the code is read: what the manifest, the
    entries' names and their lengths already say -- a cap passed, a step no
    manifest names, a taken id, no build worker -- costs the same to refuse
    however much code the package holds. A format-2 package is held to its code
    caps, and refused where its root claims the id of an item loaded here:
    everything else about it is read from its items. A pass says nothing of the
    code, which :func:`check_package` still gates.
    """
    if package.format_version == CLOSURE_FORMAT:
        _refuse_past_code_caps(package, package.closure())
        root_id = _claimed_root_id(package)
        if already_loaded is not None and root_id in already_loaded:
            raise CatalogImportConflict(_loaded_already(root_id), occupant=root_id)
        return
    _checked(package, recorded, already_loaded, rebuild, config, None, holder)


def _claimed_root_id(package: ClsPackage) -> str | None:
    """The id the root's document claims, read as JSON and not as an item, or
    ``None`` where it claims none that can be read: enough to refuse a kit whose
    root is loaded here already before its recipes are read, and nothing more.
    The reading checks the document, and the id, in full."""
    for listed in package.closure():
        if listed.key != package.root:
            continue
        try:
            document = json.loads(package.entries.get(listed.entry(ITEM_DOCUMENT), b""))
        except (ValueError, RecursionError):
            return None
        claimed = document.get("id") if isinstance(document, dict) else None
        return claimed if isinstance(claimed, str) else None
    return None


def _loaded_already(item_id: str) -> str:
    """What is said of an id a loaded catalog item answers to."""
    return f"a catalog item called {item_id!r} is already loaded here; importing would replace it"


def _checked(
    package: ClsPackage,
    recorded: Mapping[str, Any] | None,
    already_loaded: Collection[str] | None,
    rebuild: Rebuilder | None,
    config: Settings | None,
    verify: Verifier | None,
    holder: str,
) -> tuple[CatalogManifest, Path, Accepted | None]:
    """The refusals made before staging, in their order, and what staging needs
    from them: the manifest, where the item will go and the signature it
    carries, if one this engine trusts. ``verify`` gates the steps' code; with
    ``None`` the code is not read, for :func:`check_unread`."""
    # Checked before anything is unpacked, and before the checks below, since
    # it costs one set intersection. A caller handing over a key this engine
    # writes itself is a build with a bug in it, and finding out after the whole
    # package has been staged makes it an unnamed failure at the end of a long
    # operation instead of a refusal at the start of a short one.
    overwritten = sorted(set(recorded or ()) & ENGINE_PROVENANCE_KEYS)
    if overwritten:
        raise CatalogImportError(
            f"an arrival cannot record {', '.join(repr(k) for k in overwritten)}: "
            f"the provenance record must stay what the import witnessed"
        )

    # Before the code gate: the manifest is checked without reading any step's
    # code, and a package past the step or code caps, or carrying step code no
    # step names, is refused before the gate parses code that would never be
    # built.
    manifest, item_dir = _placement(package, holder=holder)

    # Before anything is written. The gate is the reason this import exists: the
    # publisher's gate may have seen the package once, and a package that
    # arrived any other way was never seen at all. Code that fails it must not
    # reach the catalog, where the next load would run it.
    if verify is not None:
        refuse_gated(verify(package))

    _serialised(manifest)
    item_id = manifest.id

    _claim(holder)
    _ensure_writable(item_dir.parent)
    if already_loaded is not None:
        # Before anything is built: a package refused for its name costs nothing.
        _reject_taken(item_id, item_dir, already_loaded, holder=holder)

    # Before staging, like every other refusal of what the package carries.
    signed = _signature(package, manifest, config or settings)
    if signed is None and rebuild is None:
        # A package taken on a signature is not rebuilt, and a caller passing
        # its own rebuild answers for where it runs; anything else needs the
        # build worker, and whether this engine has one is known now.
        try:
            require_builder(config or settings)
        except RebuildUnavailable as exc:
            raise CatalogImportNoBuilder(
                f"this package was not imported: {exc}", transient=exc.transient
            ) from exc
    return manifest, item_dir, signed


def place_staged(staged: StagedImport, *, already_loaded: Collection[str] = ()) -> ImportResult:
    """Put a staged package where the catalog finds it, or refuse.

    A refusal leaves the staging directory as it is, so a caller that makes room
    can place it again. :func:`discard_staged` removes it once the caller is
    done, which after a placement finds nothing to remove.
    """
    _reject_taken(staged.manifest.id, staged.item_dir, already_loaded, holder=staged.holder)
    try:
        staged.staging.rename(staged.item_dir)
    except OSError as exc:
        logger.exception("could not put the imported item %r in place", staged.manifest.id)
        raise CatalogImportUnavailable("could not write the imported catalog") from exc
    return ImportResult(item_dir=staged.item_dir, package=staged.package, manifest=staged.manifest)


def discard_staged(staged: StagedImport) -> None:
    """Remove what is left of a staged package.

    Staging sits outside every root anything scans, so nothing else would
    remove a leftover: it would stay on the data volume, the package's code and
    its rebuild with it.
    """
    shutil.rmtree(staged.staging, ignore_errors=True)


def _staged(
    package: ClsPackage,
    manifest: CatalogManifest,
    staging: Path,
    origin: str,
    recorded: Mapping[str, Any] | None,
    rebuild: Rebuilder | None,
    config: Settings | None,
    signed: Accepted | None = None,
    installed_by: str | None = None,
    motion: bytes | None = None,
) -> CatalogManifest:
    """Write the item into ``staging``: the steps' code, their rebuild or, where
    ``signed``, the part files the signature vouches for, its picture, the
    provenance and the manifest. Returns the manifest written.

    ``motion``, given, is kept as the rebuilt step's motion (:func:`_authored`).
    """
    try:
        _write_entries(package, (step.code for step in manifest.steps), staging)
        if signed is None:
            rebuilt = _rebuild(
                manifest,
                staging,
                rebuild,
                config or settings,
                _most_step_code(package),
                _rebuild_caps.MOST_KIT_KEPT_BYTES if package.opening else None,
            )
            manifest = _as_rebuilt(manifest, rebuilt, staging)
            if motion is not None:
                manifest = _authored(manifest, staging, motion)
            vouched = ("rebuilt", _rebuild_record(rebuilt))
        else:
            parts = (path for step in manifest.steps for path in step.artifacts.values())
            _write_entries(package, parts, staging)
            vouched = ("signed", _signed_record(signed))
        manifest = _drawn(manifest, staging)
        document = _serialised(manifest)
        provenance = _provenance(package, manifest.id, origin, recorded)
        provenance[vouched[0]] = vouched[1]
        if installed_by is not None:
            provenance[INSTALLED_BY] = installed_by
        # Both through staging held once, so a link put in its place between
        # them takes neither.
        with held_dir(staging) as held:
            write_new(held, "source.json", (json.dumps(provenance, indent=2) + "\n").encode())
            # Last: a directory holding a manifest is an item, so writing it
            # earlier would publish a half-built one to anything that scans while
            # we work. What is written is the manifest as checked, not as
            # received — anything this side did not validate has no business
            # being obeyed later.
            write_new(held, "manifest.json", document.encode())
        # Read back as the catalog reads it, before it is put where the catalog
        # looks. The manifest now names what the rebuild wrote or the signature
        # vouched for, and a motion that does not play over the parts drawn
        # would otherwise leave an item holding its id that no load will take.
        try:
            load_manifest(staging)
        except ValueError as exc:
            # Read where it was staged, so it can name the server's directories.
            said = told_logged(str(exc), logger, "an imported item would not load")
            raise CatalogImportError(f"the imported item would not load: {said}") from exc
    except (RebuildRefused, RebuildUnavailable) as exc:
        raise rebuild_refusal(exc) from exc
    except OSError as exc:
        logger.exception("could not write the imported catalog into %s", staging)
        raise CatalogImportUnavailable("could not write the imported catalog") from exc
    return manifest


def _serialised(manifest: CatalogManifest) -> str:
    """The manifest as it will be on disk, proved readable before it is written.

    Checked as received is not the same as checked as written, and the round
    trip through JSON is lossy where the model does not mind. `NaN` is a float
    the model accepts and serialisation turns into `null`, which `bbox` has no
    room for; a lone surrogate is a string it accepts and UTF-8 cannot encode at
    all. Either one, left to the write, produces an item the loader refuses —
    after the write, with the id taken and nothing in the app able to give it
    back, which is the one outcome this whole path exists to avoid.

    So the bytes are made first and read back with the model that will read them
    later. Refusing here costs a package we could not have kept anyway.
    """
    try:
        document = manifest.model_dump_json(indent=2) + "\n"
        CatalogManifest.model_validate_json(document)
    except (ValueError, PydanticSerializationError) as exc:
        raise CatalogImportError(
            f"this package's manifest cannot be written and read back: {exc}"
        ) from exc
    return document


def _checked_manifest(package: ClsPackage) -> CatalogManifest:
    """The manifest this package carries, checked before any of it is obeyed.

    It is the document the loader obeys: it decides which file is a step's code,
    which files are that step's artifacts, and which one is the thumbnail. None
    of that has to describe anything the package actually carries. `load_manifest`
    refuses a path that leaves the item, but one that stays inside it can still
    name a file this package never carried — `load_house` joins each value onto
    the item directory, reads it, and copies the result into the store, which
    the API serves.

    So every path it names must be an entry of this package, and a step's code
    must be one of the entries the gate just read. The second rule is the one
    that matters most: the gate reads `steps/**`, the loader reads whatever this
    says, and without tying them together a manifest can point its step at a
    file the gate never opened — which reports a package whose steps all passed
    while running code that passed nothing.
    """
    if package.format_version == CLOSURE_FORMAT:
        raise CatalogImportError(
            "this package is format 2, a closure of items by key, which is opened "
            "through its root (closure_as_item) rather than staged as one item"
        )
    if not package.manifest:
        raise CatalogImportError("this package carries no catalog item to import")
    try:
        manifest = CatalogManifest.model_validate(package.manifest)
    except ValueError as exc:
        # `load_manifest` would raise this after the write otherwise, leaving an
        # item nothing can read holding its id against every later attempt.
        raise CatalogImportError(f"this package's manifest is not one we can read: {exc}") from exc

    if not manifest.id.strip():
        raise CatalogImportError("this package carries no catalog item to import")
    if len(manifest.id) > MAX_ITEM_ID_LENGTH:
        # Bounded here so it is refused as a package we will not take, rather
        # than as this machine failing to write a name too long for it.
        raise CatalogImportError(
            f"this package's item id is longer than {MAX_ITEM_ID_LENGTH} characters"
        )
    unseen = unseen_in_id(manifest.id)
    if unseen is not None:
        raise CatalogImportError(
            f"this package's item id holds {unseen}, which cannot be seen where an id is shown"
        )

    if not manifest.steps:
        # A rebuild of no steps would vouch for nothing, and importing the same
        # package again could not change that.
        raise CatalogImportError(
            "this package's manifest names no steps, so nothing in it could be rebuilt"
        )
    manifest.steps.sort(key=lambda step: step.index)
    indices = [step.index for step in manifest.steps]
    if indices != list(range(1, len(manifest.steps) + 1)):
        raise CatalogImportError(f"step indices must be contiguous from 1, got {indices}")
    # Off the manifest and the entries' names and lengths, before any step's code
    # is read: every step may name the same file, so what reading them costs is
    # not what the package weighs.
    try:
        refuse_past_step_cap(len(manifest.steps))
        # Exactly the set `verify_steps` reads, taken from the package rather
        # than re-derived, so the two can never come to disagree about what a
        # step is. The gate parses every one, which takes memory far past what
        # the file weighs, and the cap below weighs only the code a step names:
        # code no step names is code nothing here would run.
        gated = package.step_names()
        unnamed = sorted(gated - {step.code for step in manifest.steps})
        if unnamed:
            more = f" (nor {len(unnamed) - 1} more)" if len(unnamed) > 1 else ""
            raise CatalogImportError(
                f"this package carries {unnamed[0]!r} under steps/, and no step of its "
                f"manifest names it{more}"
            )
        sizes = {step.index: len(package.entries.get(step.code, b"")) for step in manifest.steps}
        for index, size in sizes.items():
            refuse_past_code_cap(index, size, _most_step_code(package))
        # Every step that names a file counts it again: each step reads and builds
        # its own copy of the code it names.
        refuse_past_package_code_cap(sum(sizes.values()))
    except RebuildRefused as exc:
        raise CatalogImportTooLarge(f"this package was not imported: {exc}") from exc

    # The entries the package carries, among which every path a manifest names
    # has to be. `cls.json` and the two the digest excludes are read here and
    # never written, and of the rest only the steps' code is, and a step's files
    # where a trusted signature stands in for their rebuild: otherwise they and
    # the picture are the rebuild's.
    carried = {name for name in package.entries if name != META_NAME} - DIGEST_EXCLUDED
    for step in manifest.steps:
        if step.code not in gated:
            raise CatalogImportError(
                f"step {step.index} names {step.code!r}, which is not one of the step files "
                "this package carries and the code check read"
            )
        # Each artifact key's kind was held to the shape of a file extension when the
        # manifest model was validated above: a kind carrying a separator, a
        # control character or three hundred characters would fail partway
        # through loading an item that is already on disk, and the id it took
        # would stay taken.
        for key, relative in step.artifacts.items():
            if relative not in carried:
                raise CatalogImportError(
                    f"step {step.index}'s {key} artifact names {relative!r}, "
                    "which this package does not carry"
                )
    # Read from what the package carries, the same check `load_manifest` makes
    # on the files. The package's motion is kept only where a trusted signature
    # stands in for the rebuild, which otherwise writes its own; either way this
    # refuses a malformed package whole, before anything is built. Every path it
    # reads was just found among the entries.
    try:
        check_motions(manifest, package.entries.get)
    except ValueError as exc:
        raise CatalogImportError(str(exc)) from exc
    if manifest.thumbnail is not None and manifest.thumbnail not in carried:
        raise CatalogImportError(
            f"this package's thumbnail names {manifest.thumbnail!r}, which it does not carry"
        )
    return manifest


def _staging_root() -> Path:
    """Where an item is built before it is a catalog item.

    Outside the scanned roots, on the same filesystem so the move into place is
    still one step. Staging inside the root it is destined for would make the
    half-built directory discoverable for as long as the write takes —
    `discover_houses` does not skip dot-prefixed names, so a concurrent startup
    load or another import's name check would find it.
    """
    root = settings.data_dir / ".importing"
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.exception("could not prepare an import under %s", root)
        raise CatalogImportUnavailable("could not prepare an import") from exc
    return root


def discard_item_dir(item_dir: Path) -> None:
    """Take a received item's directory out of the catalog, then delete it.

    The move is what makes the item gone, mirroring the move that made it an
    item in the first place: after it, nothing scans the directory and a fresh
    import of the same package is free to take the name back.

    Deleting a tree is not one step. Stopping partway through one — the manifest
    gone, the directory still there — is the worst state available here: nothing
    lists or reloads the item, and no import may take its name. Moving first
    means whatever a failed delete leaves behind sits outside every scanned root,
    where it is inert rather than in the way.
    """
    discard_set_aside(set_aside(item_dir, prefix=REMOVING_PREFIX))


def set_aside(item_dir: Path, *, prefix: str = REPLACED_PREFIX) -> Path:
    """Move a received item's directory out of the catalog whole, and return
    where it went.

    One rename, so the item is either in the catalog or out of it, and what is
    moved is untouched: :func:`put_back` returns it as it was, and
    :func:`discard_set_aside` deletes it.
    """
    holding = Path(tempfile.mkdtemp(dir=_staging_root(), prefix=prefix))
    aside = holding / item_dir.name
    try:
        item_dir.rename(aside)
    except OSError:
        holding.rmdir()
        raise
    return aside


def put_back(aside: Path, item_dir: Path) -> None:
    """Return a directory :func:`set_aside` moved to where it was."""
    aside.rename(item_dir)
    aside.parent.rmdir()


def keep_unrestored(aside: Path) -> Path:
    """Rename what holds a directory :func:`set_aside` moved and :func:`put_back`
    could not return, so no start removes it, and return where the directory is now.

    It can be the only copy of an item, so it is kept for its owner to put back
    by hand rather than removed with the leftovers of imports.
    """
    holding = aside.parent
    kept = holding.with_name(UNRESTORED_PREFIX + holding.name.removeprefix(REPLACED_PREFIX))
    holding.rename(kept)
    return kept / aside.name


def discard_set_aside(aside: Path) -> None:
    """Delete a directory :func:`set_aside` moved, and what holds it.

    What holds it is first renamed with ``REMOVING_PREFIX``: it is being deleted
    because nothing needs it, so whatever a delete that fails or is cut short
    leaves is a leftover a start removes, never a copy kept as an item's only one.
    The old name is kept after the prefix rather than replaced, so the new name
    is not one :func:`set_aside` makes.
    """
    holding = aside.parent
    if not holding.name.startswith(REMOVING_PREFIX):
        try:
            holding = holding.rename(holding.with_name(REMOVING_PREFIX + holding.name))
        except OSError:
            logger.exception("could not mark %s for removal; deleting it where it is", holding)
    try:
        shutil.rmtree(holding)
    except OSError:
        # The item is already out of the catalog; this is leftover bytes, not a
        # failed removal. Say so rather than reporting a removal that did not
        # finish, and rather than swallowing it.
        logger.exception("removed catalog item left files behind in staging: %s", holding)


def remove_import_leftovers() -> list[Path]:
    """Delete what an interrupted import or removal left under the staging root,
    and return what was deleted.

    Staging sits outside every root anything scans, so nothing else would: an
    import killed partway leaves its rebuild there for good. Only a directory
    named with ``STAGED_PREFIX`` or ``REMOVING_PREFIX``, not a link, and older
    than :func:`leftover_age` says of it; and nothing at all under a staging root that
    is itself a link, which would delete wherever it points. A leftover that
    cannot be deleted is logged and the rest are still tried.

    A copy a replacement set aside, under ``REPLACED_PREFIX`` or
    ``UNRESTORED_PREFIX``, is never removed: a replacement cut short between
    moving it aside and placing what replaces it, or one that could not put it
    back, leaves it the only copy of its item. One as old is logged instead, so
    its owner can put it back under the catalog or delete it.
    """
    root = settings.data_dir / ".importing"
    try:
        if not root.exists():
            return []
        if root.is_symlink():
            logger.warning("left the import staging root alone: it is a link (%s)", root)
            return []
        entries = list(root.iterdir())
    except OSError:
        logger.exception("could not look for leftover imports under %s", root)
        return []
    now = time.time()
    removed: list[Path] = []
    for entry in entries:
        removable = entry.name.startswith((STAGED_PREFIX, REMOVING_PREFIX))
        if not removable and not entry.name.startswith((REPLACED_PREFIX, UNRESTORED_PREFIX)):
            continue
        try:
            found = entry.lstat()
            if not stat.S_ISDIR(found.st_mode) or found.st_mtime > now - leftover_age(entry.name):
                continue
            if not removable:
                logger.warning(
                    "kept %s: it holds a catalog item a replacement moved aside, which may "
                    "be that item's only copy; move it back under the received catalog it "
                    "came from (%s, or a principal's folder under %s) or delete it",
                    entry,
                    imported_catalog_root(),
                    principals_root(),
                )
                continue
            shutil.rmtree(entry)
        except OSError:
            logger.exception("could not remove a leftover import: %s", entry)
            continue
        removed.append(entry)
    return removed


def _write_entries(package: ClsPackage, names: Iterable[str], staging: Path) -> None:
    """Write the package's entries ``names``, without ever handing a name to the
    filesystem that has not been checked.

    Nothing here unpacks the archive wholesale: `extractall` follows whatever
    names the archive carries, and the reader's name rules exist precisely
    because those names come from someone else.

    The code the manifest names is written, and its part files only where a
    trusted signature stands in for their rebuild. Its picture is drawn again,
    and anything else it carries is read by nothing here, so written it would
    only be a stranger's bytes inside the item for whatever reads the directory
    later.
    """
    root = staging.resolve()
    for name in dict.fromkeys(names):
        destination = (staging / name).resolve()
        if not destination.is_relative_to(root):
            raise CatalogImportError(f"{name!r} would be written outside the item")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(package.entries[name])


class _StepCodes(Sequence[str]):
    """Each step's code as written into staging, read only when it is asked for.

    Not a list read up front: every step may name the same file, and the same
    code would then be held once for every step.
    """

    def __init__(self, staging: Path, steps: list[CatalogStep]) -> None:
        self._staging = staging
        self._steps = steps

    def __len__(self) -> int:
        return len(self._steps)

    def __getitem__(self, index):
        # By position only: nothing here takes a slice of the steps.
        return step_code_path(self._staging, self._steps[index]).read_text(encoding="utf-8")


def refuse_gated(refused: Sequence[StepRefusal]) -> None:
    """Raise :class:`CatalogImportError` naming what the code gate refused, if anything."""
    if refused:
        detail = "; ".join(f"{item.path}: {', '.join(item.reasons)}" for item in refused)
        raise CatalogImportError(f"this package's code was refused and was not imported — {detail}")


def _most_step_code(package: ClsPackage) -> int:
    """The most bytes one step of ``package`` may hold: a step's cap, or the
    script's for the package this engine wrote to open a closure, whose one step
    is the kit's flattened script. Read off what the engine set in this process
    (:attr:`ClsPackage.opening`), never off anything a package says of itself."""
    return _rebuild_caps.MOST_SCRIPT_BYTES if package.opening else _rebuild_caps.MOST_CODE_BYTES


def _rebuild(
    manifest: CatalogManifest,
    staging: Path,
    rebuild: Rebuilder | None,
    config: Settings,
    most_code: int,
    most_kept: int | None = None,
) -> list[RebuiltStep]:
    """Every step rebuilt from its code as written into ``staging``, into ``artifacts/``,
    each held to ``most_code`` bytes, and their files together to ``most_kept``
    where one is given."""
    return rebuild_steps(
        _StepCodes(staging, manifest.steps),
        staging / "artifacts",
        scale=get_domain(manifest.domain).export_scale,
        settings=config,
        rebuild=rebuild,
        most_code=most_code,
        most_kept=most_kept,
    )


def _as_rebuilt(
    manifest: CatalogManifest, rebuilt: list[RebuiltStep], staging: Path
) -> CatalogManifest:
    """The manifest with each step's files, size, part names and placements the rebuild's.

    The part names too: the package's are its author's labels, and the rebuild
    reads the names the code gives its parts, which are what the files are. So
    the placements: a step the rebuild kept in solids says where its parts place
    them as the rebuild placed them, and one it did not says nothing of solids.
    """
    steps = [
        step.model_copy(
            update={
                "artifacts": {
                    key: path.relative_to(staging).as_posix() for key, path in built.files.items()
                },
                "geometry": StepGeometry(volume=built.volume, bbox=built.bbox),
                "parts": built.parts,
                "placements": (
                    None
                    if built.placements is None
                    else [StepPlacement(**placing) for placing in built.placements]
                ),
            }
        )
        for step, built in zip(manifest.steps, rebuilt, strict=True)
    ]
    return manifest.model_copy(update={"steps": steps})


def _authored(manifest: CatalogManifest, staging: Path, motion: bytes) -> CatalogManifest:
    """The manifest with ``motion`` as its one step's motion, written over the
    motion the step's rebuild measured.

    For a closure's opening, whose code is its root flattened: the measured
    motion is the build's guess at an order and its headings, where the closure
    states both, sub-assembly by sub-assembly. ``motion`` is the engine's own,
    flattened from the checked closure and handed over in process; it never
    comes from a package, so a package that claims to open a closure is rebuilt
    and measured like any other. It is read back with the manifest before the
    item is placed, so one that does not play over the rebuilt parts refuses the
    import rather than being kept.

    The rebuild's file is removed, not written through: what is at its name is
    whatever the build left there.
    """
    (step,) = manifest.steps
    step_dir = staging / "artifacts" / f"step-{step.index}"
    with held_dir(step_dir) as held:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(MOTION_FILE, dir_fd=held)
        write_new(held, MOTION_FILE, motion)
    relative = (step_dir / MOTION_FILE).relative_to(staging).as_posix()
    authored = step.model_copy(update={"artifacts": {**step.artifacts, MOTION_KIND: relative}})
    return manifest.model_copy(update={"steps": [authored]})


def _drawn(manifest: CatalogManifest, staging: Path) -> CatalogManifest:
    """The manifest with a thumbnail the engine drew from the rebuild, or with none.

    The package's own picture is one of its files, and a file made to trip a
    viewer reads like any other, so the picture kept is the engine's drawing of
    what it built. A rebuild that left no mesh to draw, one past
    :data:`DRAWN_MOST_BYTES`, past the triangles or the time a drawing is held
    to, or one the drawing fails on for any reason leaves the item without a
    picture rather than refusing it: an item listed without one is the lesser
    failure, and the mesh is somebody else's code's output.
    """
    try:
        drawn = render_item_thumbnail(
            staging,
            manifest,
            most_bytes=DRAWN_MOST_BYTES,
            most_drawn=DRAWN_MOST_TRIANGLES,
            most_seconds=DRAWN_MOST_SECONDS,
        )
    except Exception as exc:  # noqa: BLE001 - any failure to draw leaves no picture
        logger.warning("drew no thumbnail for the imported item %r: %s", manifest.id, exc)
        drawn = None
    return manifest.model_copy(update={"thumbnail": drawn})


def _signature(package: ClsPackage, manifest: CatalogManifest, config: Settings) -> Accepted | None:
    """The trusted signature standing in for this package's rebuild, or ``None``
    to rebuild it.

    A signature from a trusted signer that does not hold refuses the package,
    as every other check of what a package carries does: rebuilding instead
    would take a forged or mistaken signature as if it were not there.
    """
    try:
        signed = accepted(package, manifest.steps, config.trusted_signers)
    except SignatureRefused as exc:
        raise CatalogImportError(f"this package was not imported: {exc}") from exc
    if signed is None and SIGNATURE_NAME in package.entries and config.trusted_signers:
        logger.info(
            "the signature of package %s does not stand in for its rebuild",
            package.canonical_digest,
        )
    return signed


def _signed_record(signed: Accepted) -> dict[str, Any]:
    """What ``source.json`` keeps of a signature taken in place of a rebuild: who
    signed, the sha256 of their key, and each step's key."""
    return {
        "signer": signed.signer,
        "key_sha256": signed.key_sha256,
        "steps": [{"index": index, "key": key} for index, key in sorted(signed.keys.items())],
    }


def _rebuild_record(rebuilt: list[RebuiltStep]) -> dict[str, Any]:
    """What ``source.json`` keeps of the rebuild: each step's key, or why it has none."""
    return {
        "steps": [
            {"index": built.index, "key": built.key}
            if built.key is not None
            else {"index": built.index, "key": None, "unkeyed": built.unkeyed}
            for built in rebuilt
        ]
    }


def _provenance(
    package: ClsPackage, item_id: str, origin: str, recorded: Mapping[str, Any] | None = None
) -> dict:
    """What is actually known about where this item came from.

    Not the original authoring record — the package does not carry one, and
    claiming it would be describing something we did not witness. The author and
    the handle are what the publisher confirmed when the package was made, and
    are left out when the package was made by nobody signed in.

    The handle is carried alongside the name rather than instead of it. It is
    the stronger of the two — unique, chosen, and refused by a publisher when
    a package claims one its uploader does not hold — so dropping it while
    keeping the name would record the weaker claim and discard the one worth
    having.

    ``recorded`` is kept apart from the sentence above and from the note,
    because what belongs in it is only what the arrival itself answers for. The
    content version sits in the note instead: the uploader writes it into the
    package, and a value nobody checked would read as verified next to ids that
    were. Its keys are refused where they would overwrite one of this engine's
    own — an arrival may add to the record, never rewrite what the import
    witnessed.

    What the package says it was itself derived from is kept beside ``recorded``
    rather than folded into it: where this copy came from and what it was made
    from are two different facts, and the second is the publisher's claim rather
    than anything this side saw.

    Nothing here reads it back yet. It is recorded because this file is the only
    place it survives — the package is not kept after the import — and a copy
    made from this item names *this* listing, which is the honest answer and
    does not need it. Which keys this engine owns, and what an arrival may add
    beside them, is in `docs/extending/README.md` under "Recording what your
    build knows"; read it before giving any of this a second meaning.
    """
    record = {
        "dataset": f"imported from {origin}",
        "representation": "imported",
        "license": package.meta.get("license"),
        "id": item_id,
        "note": (
            f"content version {package.meta.get('content_version')}, "
            f"digest {package.canonical_digest}"
        ),
    }
    for key in ("author", "author_handle"):
        claimed = package.meta.get(key)
        if isinstance(claimed, str) and claimed.strip():
            record[key] = claimed
    # Refused up in `import_package`, before anything was unpacked, so by here
    # there is nothing left to check — only to copy.
    for key, value in (recorded or {}).items():
        record[key] = dict(value) if isinstance(value, Mapping) else value
    carried = _carried_derivation(package.meta.get("derived_from"))
    if carried is not None:
        record["derived_from"] = carried
    opened = package.meta.get("closure")
    if (
        isinstance(opened, Mapping)
        and isinstance(opened.get("root"), str)
        and KEY_SHAPE.match(opened["root"])
        and isinstance(opened.get("digest"), str)
    ):
        # The closure this item opens, as the package that opens it says. A
        # claim, which nothing trusts as said: a load takes the root's
        # interface from the store only where the closure stored under that
        # root flattens to this item's script (:func:`cadless.catalog.loader`).
        record["closure"] = {"root": opened["root"], "digest": opened["digest"]}
    return record


def _carried_derivation(claimed: object) -> dict[str, Any] | None:
    """The package's own derivation claim, if it is one at all.

    Read defensively for the same reason every other value out of a package is:
    this file is written now and read later, and a value of the wrong type would
    be carried into a listing nobody can ask about. A record naming no catalogue
    is not a reference and is dropped rather than written empty.
    """
    if not isinstance(claimed, Mapping):
        return None
    catalog_id = _recorded_text(claimed.get("catalog_id"))
    if not catalog_id:
        return None
    carried: dict[str, Any] = {"catalog_id": catalog_id}
    for name in ("version_id", "digest"):
        value = _recorded_text(claimed.get(name))
        if value:
            carried[name] = value
    carried["unchanged"] = bool(claimed.get("unchanged"))
    return carried


def _ensure_writable(target: Path) -> None:
    """Probe once, before unpacking anything.

    A catalog root that cannot be written is a deployment fact, not a per-item
    failure, and discovering it halfway through leaves part of an item behind.
    """
    try:
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target, prefix=".write-probe-"):
            pass
    except OSError as exc:
        logger.exception("the imported catalog directory %s is not writable", target)
        raise CatalogImportUnavailable("the imported catalog directory is not writable") from exc


def _claim(holder: str) -> None:
    """Make ``holder``'s received root theirs before anything is written in it."""
    try:
        claim_root(holder)
    except (OSError, ValueError) as exc:
        logger.exception("could not claim the received catalog of a principal")
        raise CatalogImportUnavailable("the imported catalog directory is not writable") from exc


def _placement(package: ClsPackage, *, holder: str) -> tuple[CatalogManifest, Path]:
    """The manifest as checked, and the directory the item would occupy in
    ``holder``'s received catalogue.

    Split out because deciding whether to replace what is already there has to
    ask the same question the import asks, and asking it a second way is how the
    two answers come to differ.
    """
    manifest = _checked_manifest(package)
    try:
        target = imported_domain_dir(manifest.domain, holder=holder)
    except ValueError as exc:
        raise CatalogImportError(
            f"this package declares an unknown domain: {manifest.domain!r}"
        ) from exc

    dir_name = _dir_name(manifest.id)
    if not dir_name:
        raise CatalogImportError(
            f"{manifest.id!r} has no letters or digits to name a directory with"
        )
    return manifest, target / dir_name


def occupants_of(
    package: ClsPackage, already_loaded: Collection[str] = (), *, holder: str
) -> list[Occupation]:
    """Everything standing where this package would go, without moving any of it.

    The import refuses at the first one it meets, which is the right answer when
    the answer is no. It is the wrong shape for a caller offering to clear the
    way: removing what the refusal named and trying again can simply meet the
    next one, having already taken something away. This reports all of them, so
    that decision can be made before anything is removed.
    """
    manifest, item_dir = _placement(package, holder=holder)
    seen: dict[tuple[str, Path | None], Occupation] = {}
    for occupation in _occupations(manifest.id, item_dir, already_loaded, holder=holder):
        # Keyed on where as well as who. One id can be answered to twice — a
        # received item and a bundled sample both called `l-bracket` — and
        # folding those together by name would hide the one that cannot be
        # removed behind the one that can.
        seen.setdefault((occupation.occupant, occupation.where), occupation)
    return list(seen.values())


def _occupations(
    item_id: str, item_dir: Path, already_loaded: Collection[str], *, holder: str
) -> Iterator[Occupation]:
    """Each way something already here answers to a package's name.

    Three checks because the three records disagree. The store is the one that
    decides a takeover and the one that outlives what it describes: an item
    removed without being cleared leaves a project behind, and an import
    matching it would have `load_house` clear the project that id named.

    Two more because the other two names do not mean the same thing. The catalog
    keys on the manifest id rather than the directory, so an import sharing an
    id would take over the existing item at the next load, silently and
    including a bundled sample. The directory, meanwhile, is a lossy fold of
    the id: `My Part` and `my-part` are different items by every check that
    looks at the id and the same directory on disk, so guarding only the id
    would let the second import replace the first one's files while the store
    went on pointing at them.
    """
    if item_id in already_loaded:
        yield Occupation(
            occupant=item_id,
            # Where an id loaded in the store actually lives is not something
            # the store records, so it is looked up: a bundled sample and a
            # received item can both answer to one, and only one of them is
            # ours to take away.
            where=_received_dir_seen_by(item_id, holder),
            message=_loaded_already(item_id),
        )
    if item_dir.exists():
        # Named by the fold rather than by the path: the fold is theirs, made
        # out of the id they sent, and it is the part they can do something
        # about. Where it sits is this machine's, and this endpoint answers
        # anyone.
        yield Occupation(
            # What is in the way, which need not be what met it: the directory
            # is a fold of the id, so the occupant may answer to another one.
            # Falling back to the incoming id names a directory nothing claims
            # — which is still the right thing to report, because the directory
            # itself is real and `where` says so.
            occupant=_manifest_id(item_dir) or item_id,
            where=item_dir,
            message=(
                f"{item_id!r} is stored under the name {item_dir.name!r}, and a catalog item "
                "is already there; importing would replace it"
            ),
        )
    # Another principal's received catalogue is not among them: what they hold
    # is theirs, and is neither shown to this holder nor in its way.
    for root in (settings.catalog_root, *received_roots_seen_by(holder)):
        for existing, existing_dir in _items_under(root):
            if existing == item_id:
                yield Occupation(
                    occupant=existing,
                    where=existing_dir,
                    message=(
                        f"a catalog item called {item_id!r} is already here; "
                        "importing would take it over"
                    ),
                )


def _reject_taken(
    item_id: str, item_dir: Path, already_loaded: Collection[str], *, holder: str
) -> None:
    """Refuse an id — or a directory — something already here answers to."""
    for occupation in _occupations(item_id, item_dir, already_loaded, holder=holder):
        if occupation.where is not None:
            # Where it sits is this machine's and goes to the log; the id is
            # theirs and is told.
            logger.warning("an import of %r is blocked by %s", item_id, occupation.where)
        raise CatalogImportConflict(occupation.message, occupant=occupation.occupant)


def _items_under(root: Path, unread: list[Path] | None = None) -> Iterator[tuple[str, Path]]:
    """Every (id, directory) pair a catalog root holds.

    A directory whose manifest cannot be read claims no id and is skipped — it
    is not an item anything can look up, only one `discover_houses` counts.

    A directory that cannot be read at all costs only itself, the way `load_all`
    treats an item it cannot load: this walk answers `GET /catalog` now, and one
    unreadable directory should not take the whole listing down with it.

    ``unread`` collects what could not be read, for the caller that needs to
    tell "walked it all and this id is not here" from "did not get to look".
    Absence and failure look identical in what is yielded, and a caller acting
    on absence has to know which one it has.
    """
    root = Path(root)
    if not root.exists():
        return
    try:
        domain_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    except OSError:
        logger.exception("catalog root could not be listed: %s", root)
        if unread is not None:
            unread.append(root)
        return
    for domain_dir in domain_dirs:
        try:
            names = discover_houses(domain_dir)
        except OSError:
            logger.exception("catalog directory could not be listed: %s", domain_dir)
            if unread is not None:
                unread.append(domain_dir)
            continue
        for name in names:
            item_dir = domain_dir / name
            item_id = _manifest_id(item_dir, unread)
            if item_id is not None:
                yield item_id, item_dir


def _manifest_id(item_dir: Path, unread: list[Path] | None = None) -> str | None:
    """The id a directory claims, without validating the rest of it.

    Read as a document rather than through the manifest model: an item this
    version cannot fully parse still occupies its id.

    Both ways of coming back empty answer None, because to a lookup they are the
    same: nothing here claims an id. They are not the same to a caller about to
    act on that, so a manifest that could not be *read* is recorded in ``unread``
    while one that is not valid json is not — nobody can read the second one, and
    that is a fact about the file rather than about this attempt at it.
    """
    try:
        document = json.loads((item_dir / "manifest.json").read_text())
    except OSError:
        if unread is not None:
            unread.append(item_dir)
        return None
    except ValueError:
        return None
    identifier = document.get("id") if isinstance(document, dict) else None
    return identifier if isinstance(identifier, str) else None


def imported_item_store() -> Path:
    """Where a format-2 import keeps the items it received, each under its key."""
    return settings.data_dir / ITEM_STORE_DIRNAME


@dataclass(frozen=True)
class ClosureImport:
    """What a format-2 import did: the root's key, the keys it wrote, and those the
    store already held, whose files it left as they were.

    ``openable`` is false, and ``reason`` says why: the items are checked and kept,
    and opening the root is :func:`closure_as_item`'s. Which keys were held says what
    the store had before, so a route serving more than one person scopes it.
    """

    root: str
    stored: tuple[str, ...]
    held: tuple[str, ...]
    items: Mapping[str, ItemV2]
    openable: bool = False
    reason: str = NOT_OPENABLE


@dataclass(frozen=True)
class _Checked:
    """An item of a closure as read and checked, and the document it was read from."""

    item: ItemV2
    document: dict[str, Any]

    def files(self) -> dict[str, bytes]:
        """What the store keeps of it: bytes this import writes, not the package's.

        The document in its one written form, and a solid's recipe exactly as it
        was checked, so a stored item reads back as the item that was verified.
        """
        found = {ITEM_DOCUMENT: document_bytes(self.document)}
        if isinstance(self.item.body, SolidBody):
            found[ITEM_RECIPE] = self.item.body.recipe.encode("utf-8")
        return found


def import_closure(
    package: ClsPackage,
    *,
    stored: tuple[int, int] | None = None,
    verify: Verifier | None = None,
) -> ClosureImport:
    """Check a format-2 package whole, then keep each of its items under its key.

    Nothing is written until every item is read and checked (:func:`_read_closure`),
    every recipe has passed the code gate, and the store has room. Each item the
    store holds as itself is left as it is: the key names the content, and the
    first write is the one kept. Every other is written whole into staging, every
    staged file and directory is flushed to disk, and each is then moved into
    place in one step (:func:`_place`); the store's directory is flushed once
    after. What is written is the import's own serialisation of the checked
    document and the checked recipe, never the package's bytes; the package's
    artifacts are not kept, since a part file is kept only from a rebuild and no
    schema-2 item is rebuilt yet.

    ``stored`` is how many items, and how many bytes, the store holds, from a
    caller that keeps that count; left out, the store is measured. ``verify`` is
    :func:`import_package`'s.

    Raises :class:`CatalogImportError` for a package refused for what it carries,
    :class:`CatalogImportTooLarge` past a code cap or the store's caps, and
    :class:`CatalogImportUnavailable` where the store cannot be written.
    """
    checked = _read_closure(package)
    refuse_gated((verify or verify_steps)(package))
    store = imported_item_store()
    _ensure_writable(store)
    refuse_past_store_caps(
        _measured(store) if stored is None else stored,
        {key: sum(map(len, found.files().values())) for key, found in checked.items()},
    )
    wanted = [listed.key for listed in package.closure() if not _holds(store / listed.key)]
    stored: list[str] = []
    held: list[str] = [key for key in checked if key not in wanted]
    staged: dict[str, Path] = {}
    try:
        try:
            for key in wanted:
                staged[key] = Path(tempfile.mkdtemp(dir=_staging_root(), prefix=STAGED_PREFIX))
                _write_staged(staged[key], checked[key].files())
            for key in wanted:
                (stored if _place(staged[key], store / key) else held).append(key)
            if stored:
                _flush_dir(store)
        except OSError as exc:
            logger.exception("could not store the imported items")
            raise CatalogImportUnavailable("could not write the imported items") from exc
    finally:
        for staging in staged.values():
            shutil.rmtree(staging, ignore_errors=True)
    return ClosureImport(
        root=package.root or "",
        stored=tuple(stored),
        held=tuple(sorted(held, key=list(checked).index)),
        items={key: found.item for key, found in checked.items()},
    )


#: Where the step that opens a closure's root keeps its code, in the package
#: that opens it.
OPENED_STEP = "steps/01.py"

#: How many sources it takes to fill the format-2 store: each holds at most this
#: share of its items and of its bytes. A source is whoever imports: the store
#: is shared, and without a bound of its own one source could take all of it
#: from everyone else. A key counts once for each source holding it, and only
#: once for one.
SOURCES_TO_FILL_THE_STORE = 8
MOST_HELD_ITEMS_PER_SOURCE = MOST_STORED_ITEMS // SOURCES_TO_FILL_THE_STORE
MOST_HELD_BYTES_PER_SOURCE = MOST_STORED_BYTES // SOURCES_TO_FILL_THE_STORE


@dataclass(frozen=True)
class ClosureOpening:
    """A format-2 package as the format-1 package that opens its root, and what the
    store keeps of each of its items.

    ``package`` is the root as one catalog item: one step, whose code is the
    closure's flattened script (:func:`~cadless.catalog.flatten.flatten`), so a
    version of it builds what the closure builds and every reader of a script
    reads it. ``sizes`` gives, by key, the bytes the store keeps for each item;
    ``root`` is the closure's root key. ``motion`` is the flattened motion, the
    file the opened version plays (:func:`import_package`'s ``motion``), or
    ``None`` where the rebuild's measured motion is kept: where nothing in the
    closure comes off along anything, or its motion would not be kept
    (:func:`_playable`).
    """

    package: ClsPackage
    sizes: Mapping[str, int]
    root: str
    motion: bytes | None = None


def closure_items(package: ClsPackage) -> dict[str, ItemV2]:
    """The items of the closure ``package`` carries, by key, each read and checked
    as :func:`import_closure` reads it.

    For a caller that builds the closure rather than keeps it. It parses each
    item's recipe in this process, so it is for a package whose code a confined
    reading has already read within its limits (:mod:`cadless.catalog.confined`).
    Raises :class:`CatalogImportError` as :func:`import_closure` does.
    """
    return {key: found.item for key, found in _read_closure(package).items()}


def kit_plan(package: ClsPackage, root: str):
    """The plan to rebuild the closure ``package`` carries leaf by leaf
    (:func:`cadless.catalog.leafwise.plan_of`), or ``None`` where its root is one
    solid, whose script is run as any step's is.

    So too where this engine rebuilds no kit leaf by leaf, its budget for one
    set to nothing (``settings.import_kit_budget_secs``): the kit's script is
    then run within an import's budget for its steps.

    Refuses as a rebuild does: :class:`CatalogImportNoBuilder` where this engine
    has no build worker or the worker names no toolchain to key the leaves
    with, and :class:`CatalogImportError` where the closure cannot be keyed.
    """
    from cadless.catalog import leafwise  # noqa: PLC0415 - it imports the closure's builder
    from cadless.solid_store import SolidStore  # noqa: PLC0415 - as above

    if settings.import_kit_budget_secs <= 0:
        return None
    items = closure_items(package)
    try:
        require_builder(settings)
        scale = get_domain(items[root].domain).export_scale
        return leafwise.plan_of(items, root, SolidStore.for_settings(settings), scale)
    except (RebuildRefused, RebuildUnavailable) as exc:
        raise rebuild_refusal(exc) from exc


def kit_directory() -> Path:
    """A new directory a kit's rebuild writes its files into before the item is
    staged: in staging's own root, under a prefix of a staged import's, so one
    a crash leaves is removed as any staged import's is, once it is as old as
    no kit's rebuild can be (:func:`leftover_age`)."""
    return Path(tempfile.mkdtemp(dir=_staging_root(), prefix=KIT_PREFIX))


#: The file in the data directory whose lock is the turn at rebuilding a kit.
KIT_TURN_FILE = "kit-rebuild.lock"


def _kit_turn():
    """Take the turn at rebuilding a kit among every process that shares the data
    directory, and return the open file that holds it: closing it gives the
    turn back, and so does the process ending. ``None`` where there is no
    lock to take, on a system or a filesystem without one.

    An API holds its own kits to one at a time by itself; a second process --
    the command line beside a running API, or another API on the same data --
    knows nothing of that, and each would find the store without the leaf the
    other was building, build it too, and hold the worker's memory beside it.
    A lock on a file of its own, never replaced, as the ledger's is. Not waited
    for: a rebuild takes hours. Raises :class:`CatalogImportNoBuilder`, to be
    tried again, where another process holds it.
    """
    try:
        import fcntl  # noqa: PLC0415 - POSIX only, and only a kit's rebuild takes it
    except ImportError:  # pragma: no cover - this project ships and tests on Linux
        return None
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with held_dir(settings.data_dir.resolve()) as held:
        handle = open_to_append(held, KIT_TURN_FILE)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise CatalogImportNoBuilder(
            "this package was not imported: another process on this machine is rebuilding "
            "a kit, and kits are rebuilt one at a time; send this one again once that "
            "import has finished",
            transient=True,
        ) from None
    except OSError:
        # No locking on this mount: nobody can take the turn, so nobody is refused it.
        logger.warning(
            "no file locking under %s; kits are not held to one at a time across processes",
            settings.data_dir,
        )
        handle.close()
        return None
    return handle


async def rebuilt_kit(plan, *, store, progress=None, closing=None):
    """Rebuild the kit ``plan`` leaf by leaf, into a directory of its own, and return
    what was built (:func:`cadless.catalog.leafwise.rebuild_kit`).

    What every import of a closure does with its plan (:func:`kit_plan`),
    whichever way the package arrived, so each rebuilds the kit the same way,
    with this engine's settings and solid store, and refuses in the same
    words. ``store`` is the engine's store, which records the leaves;
    ``progress`` and ``closing`` are the rebuild's. The caller hands the
    result's ``rebuild`` to :func:`stage_package` or :func:`import_package` in
    place of a run of the kit's script, and removes its ``directory`` once the
    import has ended. One kit at a time among the processes sharing the data
    directory (:func:`_kit_turn`), for as long as its leaves are built.

    Where the rebuild stops, the directory is removed here and the refusal is
    raised as an import's: :class:`CatalogImportNoBuilder` where the worker
    gave nothing, :class:`CatalogImportTooLarge` or :class:`CatalogImportError`
    where a leaf or the kit was refused.
    """
    import asyncio  # noqa: PLC0415 - only a kit's rebuild awaits anything here

    from cadless.catalog import leafwise  # noqa: PLC0415 - it imports the closure's builder
    from cadless.solid_store import SolidStore  # noqa: PLC0415 - as above

    turn = await asyncio.to_thread(_kit_turn)
    try:
        directory = await asyncio.to_thread(kit_directory)
        try:
            return await leafwise.rebuild_kit(
                plan,
                directory,
                store=store,
                solids=SolidStore.for_settings(settings),
                settings=settings,
                progress=progress,
                closing=closing,
            )
        except BaseException as stopped:
            await asyncio.to_thread(shutil.rmtree, directory, ignore_errors=True)
            if isinstance(stopped, RebuildRefused | RebuildUnavailable):
                raise rebuild_refusal(stopped) from stopped
            raise
    finally:
        if turn is not None:
            turn.close()


def rebuild_refusal(exc: RebuildRefused | RebuildUnavailable) -> CatalogImportError:
    """The refusal of an import that ``exc``, a rebuild's, comes to."""
    said = f"this package was not imported: {exc}"
    if isinstance(exc, RebuildUnavailable):
        return CatalogImportNoBuilder(said, transient=exc.transient)
    return CatalogImportTooLarge(said) if exc.too_large else CatalogImportError(said)


def closure_as_item(package: ClsPackage) -> ClosureOpening:
    """Read and check the closure ``package`` carries, and write its root as a
    format-1 package of one step.

    Every refusal :func:`import_closure` makes for what the package carries is
    made here too, and so is the flatten's, before anything is written. The
    package written is the import's own: its step is the engine's script, never
    the sender's bytes, and it is rebuilt as any format-1 package is.
    Its ``cls.json`` records the closure it opens (``closure``: the root's key and
    the format-2 package's digest), inside its own digest.

    Raises :class:`CatalogImportError` for a package refused for what it carries,
    and :class:`CatalogImportTooLarge` past a code cap or where the script would
    be.
    """
    return opening_of(*opening_parts(package))


def opening_parts(
    package: ClsPackage,
) -> tuple[dict[str, bytes], dict[str, int], str, bytes | None]:
    """What opening ``package`` comes to, as plain values: the entries of the
    format-1 package that opens its root, each item's stored size by key, the
    root's key and the motion the opening keeps.

    All of what :func:`closure_as_item` costs is here -- every recipe read,
    gated and flattened -- apart from what it returns, so that a caller can run
    it in a process of its own and carry the answer back
    (:mod:`cadless.catalog.confined`). Refuses as :func:`closure_as_item` does.
    """
    # One clock for all of it: reading and gating the recipes is as much of
    # what an opening costs as flattening them.
    started = time.thread_time()
    checked = _read_closure(package)
    refuse_gated(verify_steps(package))
    root_key = package.root or ""
    try:
        flat = flatten(
            {key: found.item for key, found in checked.items()},
            root_key,
            seconds=MOST_OPENING_SECONDS,
            spent=time.thread_time() - started,
        )
    except FlattenRefused as exc:
        raise CatalogImportError(
            f"this package's root cannot be opened as one script: {exc}"
        ) from exc
    except RebuildRefused as exc:
        raise CatalogImportTooLarge(f"this package was not imported: {exc}") from exc
    root = checked[root_key].item
    manifest = {
        "id": root.id,
        "name": root.name,
        "domain": root.domain,
        "steps": [{"index": 1, "instruction": f"Build {root.name}", "code": OPENED_STEP}],
    }
    meta = {
        "format_version": FORMAT_ONE,
        "content_version": package.meta["content_version"],
        "license": package.meta["license"],
        "title": root.name,
        "domain": root.domain,
        "included_fields": ["steps"],
        MANIFEST_KEY: manifest,
        "closure": {"root": root_key, "digest": package.canonical_digest},
    }
    entries = {
        META_NAME: json.dumps(meta, sort_keys=True, ensure_ascii=False).encode("utf-8"),
        OPENED_STEP: flat.code.encode("utf-8"),
    }
    sizes = {key: sum(map(len, found.files().values())) for key, found in checked.items()}
    return entries, sizes, root_key, _playable(flat)


def opening_of(
    entries: Mapping[str, bytes], sizes: Mapping[str, int], root: str, motion: bytes | None
) -> ClosureOpening:
    """The opening :func:`opening_parts` answered with, its package read back and
    marked as the engine's own. Reads no code: a package is read for its shape.

    Raises :class:`CatalogImportError` where the entries are not a package.
    """
    try:
        opened = replace(read_cls(zipped(dict(entries))), opening=True)
    except (ClsError, PackError) as exc:
        raise CatalogImportError(f"this package's root cannot be opened: {exc}") from exc
    return ClosureOpening(package=opened, sizes=dict(sizes), root=root, motion=motion)


def _playable(flat: Flattened) -> bytes | None:
    """The flattened motion as the file the opened item keeps, or ``None`` where
    the item is to keep the motion its rebuild measures.

    Settled here, before any hold is recorded or anything is built, as the
    read-back after the rebuild would settle it: the opened step draws one part
    for each of the flattened parts, or none where there is only one, so a
    motion that would not play over those is not handed on. Neither is one past
    :data:`~cadless.assembly_motion.MAX_MOTION_BYTES`, which every step's
    instructions are copied into. Handed on, either would refuse, at the end of
    its build, a closure that imports with the measured motion; so each falls
    back to that motion, logged.

    The instructions are counted before the file is written: each character is
    at least a byte of it, so a motion whose instructions alone are past the cap
    is never written out to be measured.
    """
    if flat.motion is None:
        return None
    texts = (text for record in flat.motion.get("items", {}).values() for text in record["text"])
    if sum(map(len, texts)) > MAX_MOTION_BYTES:
        logger.info("the closure's motion holds more instructions than a motion may take")
        return None
    raw = flat.assembly_json()
    drawn = len(flat.parts)
    try:
        read_motion(raw, range(drawn if drawn >= MIN_DRAWN_PARTS else 0))
    except ValueError as exc:
        logger.info("the closure's motion is not kept; its rebuild's is: %s", exc)
        return None
    return raw


def refuse_past_source_quota(held: Mapping[str, int], sizes: Mapping[str, int]) -> None:
    """Refuse an import that would take one source past its quota.

    ``held`` gives, by key, the bytes of each key the source holds now; ``sizes``
    those of the closure it imports. Only keys new to the source count, so
    importing again what it holds costs it nothing. Raises
    :class:`CatalogImportTooLarge` past :data:`MOST_HELD_ITEMS_PER_SOURCE` keys or
    :data:`MOST_HELD_BYTES_PER_SOURCE` bytes.
    """
    adding = {key: size for key, size in sizes.items() if key not in held}
    items = len(held) + len(adding)
    size = sum(held.values()) + sum(adding.values())
    if items > MOST_HELD_ITEMS_PER_SOURCE or size > MOST_HELD_BYTES_PER_SOURCE:
        raise CatalogImportTooLarge(
            f"this package was not imported: you hold {len(held)} imported items of "
            f"{sum(held.values())} bytes, and one source holds at most "
            f"{MOST_HELD_ITEMS_PER_SOURCE} items and {MOST_HELD_BYTES_PER_SOURCE} bytes, "
            f"which {len(adding)} more of {sum(adding.values())} bytes would pass; "
            "remove some of yours first"
        )


def remove_unheld_items(held: Collection[str]) -> list[str]:
    """Take every item out of the format-2 store whose key is not in ``held``; the keys
    taken out.

    For an import cut short between keeping its items and letting go of its holds,
    whose items nobody would otherwise ever remove. Only an entry named as a key
    is touched: anything else in the store is no item.
    """
    store = imported_item_store()
    try:
        with os.scandir(store) as entries:
            names = [entry.name for entry in entries]
    except FileNotFoundError:
        return []
    removed = []
    for name in sorted(names):
        if KEY_SHAPE.match(name) and name not in held and remove_stored_item(name):
            removed.append(name)
    return removed


def remove_stored_item(key: str) -> bool:
    """Take the item keyed ``key`` out of the format-2 store; whether one was there.

    Moved out of the store in one step and then deleted, as a catalog item is
    (:func:`discard_item_dir`), so the key is either held whole or not at all.
    Raises ``ValueError`` for a ``key`` that is not one, before anything is touched.
    """
    if not KEY_SHAPE.match(key):
        raise ValueError(f"{key!r} is not an item key")
    target = imported_item_store() / key
    if not os.path.lexists(target):
        return False
    try:
        aside = set_aside(target, prefix=REMOVING_PREFIX)
    except FileNotFoundError:
        return False
    discard_set_aside(aside)
    return True


def _holds(target: Path) -> bool:
    """Whether ``target`` holds exactly the item its name keys, and nothing else.

    It must be a directory, not a link, holding ``item.json`` as a plain file and,
    for a solid and only for one, ``steps/`` holding ``recipe.py`` as a plain
    file, with no other entry and no link anywhere; and the document must read
    back as the item its name keys. Anything else holds nothing, and an import
    replaces it: were it kept, the key would be held by something that is not it,
    for good, and a link could make what it holds change after it was checked.
    """
    try:
        if not stat.S_ISDIR(os.lstat(target).st_mode):
            return False
        top = _plain_entries(target)
        if top.get(ITEM_DOCUMENT) != "file":
            return False
        steps_dir, recipe_name = ITEM_RECIPE.split("/")
        has_steps = top.get(steps_dir) == "dir"
        if set(top) - {ITEM_DOCUMENT, steps_dir} or (steps_dir in top and not has_steps):
            return False
        if has_steps and _plain_entries(target / steps_dir) != {recipe_name: "file"}:
            return False
        found = load_manifest(target)
    except (OSError, ValueError, RecursionError):
        return False
    return (
        isinstance(found, ItemV2)
        and found.key == target.name
        and isinstance(found.body, SolidBody) == has_steps
    )


def _plain_entries(directory: Path) -> dict[str, str]:
    """Each entry of ``directory``: ``file`` or ``dir`` where it is a plain one, and
    ``other`` where it is a link or anything else."""
    found = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_symlink():
                found[entry.name] = "other"
            elif entry.is_dir(follow_symlinks=False):
                found[entry.name] = "dir"
            elif entry.is_file(follow_symlinks=False):
                found[entry.name] = "file"
            else:
                found[entry.name] = "other"
    return found


def _measured(store: Path) -> tuple[int, int]:
    """How many items ``store`` holds, and how many bytes their files hold."""
    items, size = 0, 0
    try:
        with os.scandir(store) as entries:
            for entry in entries:
                if not entry.is_dir(follow_symlinks=False):
                    continue
                items += 1
                for path in Path(entry.path).rglob("*"):
                    if path.is_file() and not path.is_symlink():
                        size += path.stat().st_size
    except OSError as exc:
        logger.exception("could not measure the imported item store")
        raise CatalogImportUnavailable("could not measure the imported item store") from exc
    return items, size


def refuse_past_store_caps(stored: tuple[int, int], sizes: Mapping[str, int]) -> None:
    """Refuse an import that would take the store past :data:`MOST_STORED_ITEMS` items
    or :data:`MOST_STORED_BYTES` bytes.

    ``stored`` is what the store holds, as (items, bytes), and ``sizes`` the bytes
    of each item of the closure. Every item of the closure is charged, held
    already or not: charged only for what the store lacks, the answer would tell
    whoever imports which of their items someone else imported. So the refusal
    names the package's own size and the caps, and nothing the store holds.
    """
    items, size = stored
    if items + len(sizes) > MOST_STORED_ITEMS or size + sum(sizes.values()) > MOST_STORED_BYTES:
        raise CatalogImportTooLarge(
            f"this package was not imported: its {len(sizes)} items of {sum(sizes.values())} "
            f"bytes would take the imported item store past what it keeps, at most "
            f"{MOST_STORED_ITEMS} items and {MOST_STORED_BYTES} bytes"
        )


def _place(staging: Path, target: Path) -> bool:
    """Move the staged item ``staging`` to ``target``; false where ``target`` already
    holds the key, which is then left as it is and is the copy kept.

    The move is tried first, and a target is moved aside only once it is found
    not to hold the key, so two imports of one key never take each other's copy
    away. What was moved aside is read again before it is removed: another
    import can have put a good copy there in between, and that one is put back.
    Each round either places this copy or finds one placed, or clears what is in
    the way; past :data:`MOST_PLACE_ATTEMPTS` of them the store is being changed
    faster than it can be read, which is reported as an import that could not be
    written. A link at the key, dangling or not, is in the way like anything else
    (``lexists``, not ``exists``).
    """
    for _ in range(MOST_PLACE_ATTEMPTS):
        try:
            staging.rename(target)
            return True
        except OSError:
            if _holds(target):
                return False
        if not os.path.lexists(target):
            continue
        try:
            aside = set_aside(target, prefix=REMOVING_PREFIX)
        except FileNotFoundError:
            continue
        if _holds(aside):
            try:
                put_back(aside, target)
                return False
            except OSError:
                pass
        discard_set_aside(aside)
    raise OSError(f"the key {target.name} changed under {MOST_PLACE_ATTEMPTS} attempts to place it")


def _write_staged(staging: Path, files: Mapping[str, bytes]) -> None:
    """Write ``files`` (relative name -> bytes) into ``staging``, each made new without
    following a link, and flush each file and then each directory to disk.

    Everything is flushed before :func:`_place` moves the directory, so a crash
    cannot leave a key naming a directory whose files never reached the disk; the
    directories are flushed once each, after all of their files.
    """
    directories = [staging]
    for relative, blob in files.items():
        *dirs, name = relative.split("/")
        where = staging
        for part in dirs:
            where = where / part
            if where not in directories:
                where.mkdir()
                directories.append(where)
        with held_dir(where) as held:
            with create(held, name) as written:
                written.write(blob)
                written.flush()
                os.fsync(written.fileno())
    for directory in reversed(directories):
        _flush_dir(directory)


def _flush_dir(directory: Path) -> None:
    with held_dir(directory) as held:
        os.fsync(held)


#: The most items one thin package may name and not carry: each not held is a
#: fetch, made before anything is checked.
MOST_FETCHED_ITEMS = 256
#: The most seconds one package's fetching takes, all of its items together: a
#: call still unanswered then is abandoned and the import refused, so it gives
#: back its place. The call itself runs on until it returns (no thread can be
#: stopped), which is why a resolver enforces its own network timeout.
MOST_FETCH_SECONDS = 120.0
#: The most resolver calls left running past a deadline before fills are
#: refused outright: each holds a thread of :data:`_FETCHERS` until it returns.
MOST_ABANDONED_FETCHES = 4
#: Where resolver calls run, apart from the import's own thread so it can stop
#: waiting: one more thread than may be abandoned, so a fill always has one.
_FETCHERS = ThreadPoolExecutor(
    max_workers=MOST_ABANDONED_FETCHES + 1, thread_name_prefix="item-resolver"
)
_abandoned = 0
_abandoned_lock = threading.Lock()
#: The most bytes the items fetched for one package hold together: what a
#: package carrying them could have held itself.
MOST_FETCHED_BYTES = MAX_UNCOMPRESSED_BYTES


def fill_thin(package: ClsPackage, held: Collection[str]) -> ClsPackage:
    """``package`` with every item it names and does not carry filled in, or refused.

    A thin package lists items by key with none of their files. An item ``held``
    names (the keys the importer holds) is filled from the store's own copy,
    where it holds that item whole; each other is fetched through the resolver a
    build registered (:mod:`cadless.catalog.resolvers`), and only the files of an
    item's layout, its document and a solid's recipe, are taken. The package
    answered carries what filled it, so every check after reads those files as
    it reads any carried item's: the key recomputed and held to the one listed,
    the caps, the gate. Nothing is written. A package carrying every item it
    lists is answered as it is.

    Each answer is weighed as it arrives, before the next is asked for: a file
    past its cap, or answers past :data:`MOST_FETCHED_BYTES` together, stop the
    fill there; and every fetch shares one deadline, :data:`MOST_FETCH_SECONDS`.

    Raises :class:`CatalogImportError` naming every item not held where no
    resolver is registered, or naming an item the resolver does not have,
    answers with files outside an item's layout, or fails on;
    :class:`CatalogImportTooLarge` past :data:`MOST_FETCHED_ITEMS`, a file's cap or :data:`MOST_FETCHED_BYTES`;
    and :class:`CatalogImportUnavailable` where the source could not be reached
    or the deadline passed.
    """
    thin = package.thin()
    if not thin:
        return package
    store = imported_item_store()
    files: dict[str, dict[str, bytes]] = {}
    wanted: list[ClosureItem] = []
    for listed in thin:
        own = _held_files(store / listed.key) if listed.key in held else None
        if own is None:
            wanted.append(listed)
        else:
            files[listed.key] = own
    if wanted:
        resolver = item_resolver()
        if resolver is None:
            raise CatalogImportError(
                "this package names items it does not carry, and this machine neither holds "
                "them nor has a source to fetch them from: "
                + ", ".join(listed.key for listed in wanted)
            )
        if len(wanted) > MOST_FETCHED_ITEMS:
            raise CatalogImportTooLarge(
                f"this package names {len(wanted)} items it does not carry, and an import "
                f"fetches at most {MOST_FETCHED_ITEMS}"
            )
        deadline = time.monotonic() + MOST_FETCH_SECONDS
        weighed = 0
        for listed in wanted:
            own = _fetched(resolver, listed, deadline)
            weighed += sum(map(len, own.values()))
            if weighed > MOST_FETCHED_BYTES:
                raise CatalogImportTooLarge(
                    f"the items this package names and does not carry hold more than "
                    f"{MOST_FETCHED_BYTES} bytes together"
                )
            files[listed.key] = own
    return package.filled(files)


def _given_back(_done: Future) -> None:
    """An abandoned resolver call has returned: its thread is free again."""
    global _abandoned
    with _abandoned_lock:
        _abandoned -= 1


def _past_deadline(listed: ClosureItem) -> str:
    return (
        f"fetching the items this package does not carry took longer than "
        f"{MOST_FETCH_SECONDS:g} seconds (at item {listed.key})"
    )


def _fetched(
    resolver: Callable[[str], Mapping[str, bytes] | None], listed: ClosureItem, deadline: float
) -> dict:
    """The files ``resolver`` answers for ``listed`` by ``deadline``, where they are an
    item's layout.

    Asked on :data:`_FETCHERS` and waited for until ``deadline`` at most: a call
    unanswered then is abandoned, and the fill is unavailable, so the import
    gives back its place; while :data:`MOST_ABANDONED_FETCHES` calls are still
    running so, nothing more is asked. Their names, types and sizes are held
    here, each file to its cap; the filled package is then read as one carrying
    them, which recomputes the key and gates the recipe. A source that cannot be
    reached, a timeout among them, is unavailable; any other failure of the
    resolver is this item refused, never a failure of the import.
    """
    global _abandoned
    with _abandoned_lock:
        if _abandoned >= MOST_ABANDONED_FETCHES:
            raise CatalogImportUnavailable(
                "items cannot be fetched now: the source has left earlier requests unanswered"
            )
    left = deadline - time.monotonic()
    if left <= 0:
        raise CatalogImportUnavailable(_past_deadline(listed))
    asked = _FETCHERS.submit(resolver, listed.key)
    try:
        answered = asked.result(timeout=left)
    except FuturesTimeout as exc:
        # One class for both: the wait running out, and the resolver's own
        # timeout, which has returned where the wait has not.
        if not asked.done():
            with _abandoned_lock:
                _abandoned += 1
            asked.add_done_callback(_given_back)
            raise CatalogImportUnavailable(_past_deadline(listed)) from None
        raise CatalogImportUnavailable(f"item {listed.key} could not be fetched") from exc
    except OSError as exc:  # TimeoutError and ConnectionError among them
        raise CatalogImportUnavailable(f"item {listed.key} could not be fetched") from exc
    except Exception as exc:
        # Its kind alone: what a resolver says may carry what its source holds.
        logger.warning("the item resolver failed on %s: %s", listed.key, type(exc).__name__)
        raise CatalogImportError(
            f"item {listed.key} could not be fetched: the source failed"
        ) from exc
    if answered is None:
        raise CatalogImportError(f"item {listed.key} is not carried, not held, and not found")
    own = dict(answered)
    if (
        set(own) - {ITEM_DOCUMENT, ITEM_RECIPE}
        or ITEM_DOCUMENT not in own
        or not all(isinstance(blob, bytes) for blob in own.values())
    ):
        raise CatalogImportError(
            f"item {listed.key} was fetched as something other than its {ITEM_DOCUMENT} and recipe"
        )
    caps = {ITEM_DOCUMENT: MOST_ITEM_DOCUMENT_BYTES, ITEM_RECIPE: _rebuild_caps.MOST_CODE_BYTES}
    for name, blob in own.items():
        if len(blob) > caps[name]:
            raise CatalogImportTooLarge(
                f"item {listed.key} was fetched with a {name} of {len(blob)} bytes, past "
                f"the {caps[name]} one may hold"
            )
    return own


#: The most stored roots of one id a load tries as the item it opens.
MOST_ROOTS_TRIED = 8


def stored_roots_named(item_id: str) -> list[str]:
    """The keys of the items the store holds whose id is ``item_id``, at most
    :data:`MOST_ROOTS_TRIED` of them in key order: where an item imported before
    its provenance named the closure it opens may find that closure's root.

    Reads each stored item's document, so it is asked once per catalog version,
    where the version holds no node.
    """
    store = imported_item_store()
    found: list[str] = []
    try:
        names = sorted(os.listdir(store))
    except OSError:
        return []
    for key in names:
        if not KEY_SHAPE.match(key):
            continue
        try:
            raw = _read_plain(store / key / ITEM_DOCUMENT, MOST_ITEM_DOCUMENT_BYTES)
            document = json.loads(raw)
        except (OSError, ValueError, RecursionError):
            continue
        if isinstance(document, dict) and document.get("id") == item_id:
            found.append(key)
            if len(found) >= MOST_ROOTS_TRIED:
                break
    return found


def stored_closure(root: str) -> dict[str, ItemV2] | None:
    """The closure the store holds under ``root``, by key, or ``None`` where it does
    not hold every item of it whole. At most as many items as a package lists."""
    store = imported_item_store()
    found: dict[str, ItemV2] = {}
    ahead = [root]
    while ahead:
        key = ahead.pop()
        if key in found:
            continue
        if not KEY_SHAPE.match(key) or len(found) >= MAX_CLOSURE_ITEMS:
            return None
        if not _holds(store / key):
            return None
        try:
            item = load_manifest(store / key)
        except (OSError, ValueError, RecursionError):
            return None
        if not isinstance(item, ItemV2):
            return None
        found[key] = item
        ahead.extend(item.member_keys())
    return found


def _held_files(target: Path) -> dict[str, bytes] | None:
    """The files of the item the store holds whole at ``target``, or ``None``."""
    if not _holds(target):
        return None
    try:
        own = {ITEM_DOCUMENT: _read_plain(target / ITEM_DOCUMENT, MOST_ITEM_DOCUMENT_BYTES)}
        if (target / ITEM_RECIPE).exists():
            own[ITEM_RECIPE] = _read_plain(target / ITEM_RECIPE, _rebuild_caps.MOST_CODE_BYTES)
    except (OSError, ValueError):
        return None
    return own


def _read_plain(path: Path, most: int) -> bytes:
    """``path``'s bytes, opened without following a link; ``ValueError`` past ``most``."""
    with open_plain(path) as held:
        data = held.read(most + 1)
    if len(data) > most:
        raise ValueError(f"{path.name} is past {most} bytes")
    return data


def _read_closure(package: ClsPackage) -> dict[str, _Checked]:
    """Every item of a format-2 package read and checked, with its document, by key.

    The reader has already held the listing to the entries: each item carrying
    any has a document, each dep is listed, there is no cycle and the root
    reaches every item; an item carrying none is refused here unless
    :func:`fill_thin` filled it in. Here each document is read as an item (:func:`item_from_document`: its
    key recomputed, its units, names, params and offers checked) and then against
    the closure: filed under its own key, listed under its own id, its listed deps
    exactly the items it places, a solid's recipe file exactly its recipe and a
    members body carrying none, each reference naming the id of the item it keys,
    placed params ones that item declares and of its types, and each offer and
    each joint end held by the member it goes through.

    The code caps are checked first, off the entries' lengths, and each recipe is
    held to its file before its document is read as an item: reading one parses
    its recipe, so this is what bounds what reading the package costs. Each
    recipe counts once, however many items place it: limits count an item's own
    files.
    """
    if package.format_version != CLOSURE_FORMAT:
        raise CatalogImportError("this package is not format 2, a closure of items")
    closure = package.closure()
    _refuse_past_code_caps(package, closure)
    checked: dict[str, _Checked] = {}
    for listed in closure:
        found = _closure_item(package, listed)
        if set(listed.deps) != set(found.item.member_keys()):
            raise CatalogImportError(
                f"item {found.item.id!r} lists deps {sorted(listed.deps)}, and places "
                f"{sorted(found.item.member_keys())}"
            )
        checked[listed.key] = found
    shown = {key: _Shown.of(found.item) for key, found in checked.items()}
    for found in checked.values():
        _check_references(found.item, checked, shown)
    return checked


def _closure_item(package: ClsPackage, listed: ClosureItem) -> _Checked:
    """The item filed under ``listed``, read strictly and held to the listing.

    Refused where the package carries no document for it: a thin package's item
    is read only once :func:`fill_thin` has filled it in.
    """
    raw = package.entries.get(listed.entry(ITEM_DOCUMENT))
    if raw is None:
        raise CatalogImportError(
            f"this package names item {listed.key} and does not carry it, and it was not "
            "filled in from what this machine holds or can fetch"
        )
    if len(raw) > MOST_ITEM_DOCUMENT_BYTES:
        raise CatalogImportTooLarge(
            f"item {listed.key}'s document is {len(raw)} bytes, and an import reads at most "
            f"{MOST_ITEM_DOCUMENT_BYTES}"
        )
    try:
        document = read_document(raw)
        _recipe_is_its_file(package, listed, document)
        item = item_from_document(document)
    except (ValueError, RecursionError) as exc:
        raise CatalogImportError(f"item {listed.key} is not one we can read: {exc}") from exc
    if item.key != listed.key:
        raise CatalogImportError(
            f"item {item.id!r} keys as {item.key} and is filed under {listed.key}"
        )
    if item.id != listed.id:
        raise CatalogImportError(
            f"item {listed.key} is {item.id!r}, and is listed as {listed.id!r}"
        )
    if len(item.id) > MAX_ITEM_ID_LENGTH:
        raise CatalogImportError(
            f"item {listed.key}'s id is longer than {MAX_ITEM_ID_LENGTH} characters"
        )
    unseen = unseen_in_id(item.id)
    if unseen is not None:
        raise CatalogImportError(
            f"item {listed.key}'s id holds {unseen}, which cannot be seen where an id is shown"
        )
    return _Checked(item=item, document=document)


def _refuse_past_code_caps(package: ClsPackage, closure: Sequence[ClosureItem]) -> None:
    """Refuse a recipe past :data:`~cadless.catalog.rebuild.MOST_CODE_BYTES`, or recipes
    past :data:`~cadless.catalog.rebuild.MOST_PACKAGE_CODE_BYTES` together, each once.

    Off the entries' lengths, before a recipe is read: what the kit's script
    would hold is the flatten's to refuse (:data:`~cadless.catalog.rebuild.MOST_SCRIPT_BYTES`),
    once what its recipes repeat is counted once."""
    total = 0
    for listed in closure:
        size = len(package.entries.get(listed.entry(ITEM_RECIPE), b""))
        if size > _rebuild_caps.MOST_CODE_BYTES:
            raise CatalogImportTooLarge(
                f"this package was not imported: item {listed.id!r}'s recipe is {size} bytes, "
                f"and an import builds at most {_rebuild_caps.MOST_CODE_BYTES} bytes of code "
                "an item"
            )
        total += size
    try:
        _rebuild_caps.refuse_past_package_code_cap(total)
    except RebuildRefused as exc:
        raise CatalogImportTooLarge(f"this package was not imported: {exc}") from exc


def _recipe_is_its_file(package: ClsPackage, listed: ClosureItem, document: object) -> None:
    """Raise ``ValueError`` unless a solid's recipe is exactly the recipe file the item
    carries, and an item of any other body carries none.

    Read off the document as JSON, before it is read as an item, so the only
    recipe the item model parses is one the code caps have already weighed.
    """
    body = document.get("body") if isinstance(document, Mapping) else None
    solid = isinstance(body, Mapping) and body.get("kind") == "solid"
    carried = package.entries.get(listed.entry(ITEM_RECIPE))
    if not solid:
        if carried is not None:
            raise ValueError(f"it carries {ITEM_RECIPE}, and its body is not a solid")
        return
    if carried is None or carried.decode("utf-8") != body.get("recipe"):
        raise ValueError(f"its {ITEM_RECIPE} is not the recipe its document states")


@dataclass(frozen=True)
class _Shown:
    """What an item shows a parent, as sets, so each offer or joint end is one lookup."""

    features: frozenset[str]
    offers: frozenset[tuple[tuple[str, ...], str]]

    @classmethod
    def of(cls, item: ItemV2) -> _Shown:
        return cls(
            features=frozenset(feature.name for feature in item.interface.features),
            offers=frozenset((tuple(o.path), o.feature) for o in item.interface.offers),
        )

    def holds(self, path: Sequence[str], feature: str) -> bool:
        """Whether ``feature`` is this item's own where ``path`` is empty, or one it
        offers down ``path`` otherwise."""
        return (tuple(path), feature) in self.offers if path else feature in self.features


def _check_references(
    item: ItemV2, checked: Mapping[str, _Checked], shown: Mapping[str, _Shown]
) -> None:
    """Refuse a placement, an offer or a joint end of ``item`` that the closure does
    not bear out."""
    if isinstance(item.body, SolidBody):
        return
    placed_by_name: dict[str, str] = {}
    for placement in item.body.members:
        placed = checked[placement.ref.key].item
        if placement.ref.id != placed.id:
            raise CatalogImportError(
                f"item {item.id!r} places {placement.ref.id!r} by the key of {placed.id!r}"
            )
        types = placed.declared_types()
        unknown = sorted(set(placement.ref.params) - set(types))
        if unknown:
            raise CatalogImportError(
                f"item {item.id!r} places {placed.id!r} with params {unknown}, which it "
                "does not declare"
            )
        try:
            typed_params(placement.ref.params, {name: types[name] for name in placement.ref.params})
        except ItemKeyError as exc:
            raise CatalogImportError(
                f"item {item.id!r} places {placed.id!r} with params that do not fit their "
                f"declared types: {exc}"
            ) from exc
        placed_by_name[placement.name] = placement.ref.key
        for copy in placement.copy_names():
            placed_by_name[copy] = placement.ref.key
    ends = [end for joint in item.body.joints for end in joint.ends]
    for what, ref in [
        *(("offers", o) for o in item.interface.offers),
        *(("joins", e) for e in ends),
    ]:
        head, *rest = ref.path
        key = placed_by_name[head]
        if not shown[key].holds(rest, ref.feature):
            raise CatalogImportError(
                f"item {item.id!r} {what} {ref.feature!r} through {ref.path}, which "
                f"{checked[key].item.id!r} does not offer"
            )
