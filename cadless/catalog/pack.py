"""Read a `.cls` container, and define what one is.

The read half, plus the vocabulary a writer needs: the layout the format
allows, the refusal types, the entry-name rule, and the canonical digest.
This build reads packages of both formats. It assembles format 2 only, a
closure of items by key (:func:`pack_closure`): that one is built from item
documents rather than from an item directory, so its writer needs nothing a
publishing build owns. A build that writes format 1 imports these definitions
from here.

Split this way because of who depends on which: core import reads a package —
`cadless.catalog.importer` reaches straight into this module — while only a
publishing build assembles one. Everything reaching this side is written by
someone else, so it is the side that has to refuse rather than repair.

The digest below is the reason the container is written to a specification
rather than to whatever a packer happens to produce. Whoever receives a package
recomputes it from the bytes that arrived and stores that value as the
package's identity, so an implementation that is merely self-consistent would
hand one over fine and disagree about what it handed over.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import re
import stat
import unicodedata
import zipfile
import zlib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, BinaryIO

from cadless.item_key import ItemKeyError, item_key
from cadless.params import extract_params, unrecordable
from cadless.validation import validate_code

# Excluded from the digest so a signature can be taken over the digest and then
# added to the package without changing the value it signs.
DIGEST_EXCLUDED = frozenset({"checksums", "signature"})

META_NAME = "cls.json"
# Format 1 carries one item and its ladder of steps; format 2 a closure of items,
# each under its key.
FORMAT_ONE = 1
CLOSURE_FORMAT = 2
SUPPORTED_FORMAT_VERSIONS = frozenset({FORMAT_ONE, CLOSURE_FORMAT})

STEPS_PREFIX = "steps/"
SIGNATURE_NAME = "signature"
# The whole layout. Everything stored is written to disk and shipped onward, so
# an unrecognised entry is refused rather than ignored — otherwise it travels by
# not being understood, and the code gate, which looks under `steps/`, never
# sees it.
ALLOWED_TOP_LEVEL = frozenset({META_NAME, "checksums", SIGNATURE_NAME})
FORMAT_ONE_PREFIXES = (STEPS_PREFIX, "artifacts/", "transcript/")
# Format 2: every item under `items/<key>/`, as its document, its recipe and its
# artifacts. A recipe sits under the item's own `steps/`, so the code gate, which
# reads every entry under a `steps/` it knows of, reads each one.
ITEMS_PREFIX = "items/"
ITEM_DOCUMENT = "item.json"
ITEM_RECIPE = STEPS_PREFIX + "recipe.py"
ITEM_ARTIFACTS_PREFIX = "artifacts/"
ALLOWED_PREFIXES = (*FORMAT_ONE_PREFIXES, ITEMS_PREFIX)
# No signature: one is defined over a format-1 package's step files, and read as
# one over a closure it would vouch for files it never named. A closure carrying
# one is refused rather than read as unsigned, so no reader that does read
# signatures can ever be handed one.
CLOSURE_TOP_LEVEL = frozenset({META_NAME, "checksums"})
# What a key is: a sha256 as 64 lowercase hex digits.
KEY_SHAPE = re.compile(r"[0-9a-f]{64}\Z")
# The fields of one item in a closure's listing.
CLOSURE_ITEM_FIELDS = frozenset({"id", "key", "deps", "bytes"})
# The most bytes `cls.json` may hold, read before any other entry is
# decompressed so that the layout its format allows is known first; the most
# items a closure lists; and the most deps one item lists. Far past any package
# a person makes, they bound what reading the listing costs before it is checked.
MAX_META_BYTES = 8 * 1024 * 1024
MAX_CLOSURE_ITEMS = 1024
MAX_ITEM_DEPS = 1024

# General purpose bit 11. A non-ASCII name without it is decoded as cp437 by
# CPython and kept as raw bytes by other readers, so the two disagree about what
# the package contains — and so would the digest.
UTF8_NAME_FLAG = 0x800

# How a member may be stored. Reading one takes an implementation of the method
# it declares, and `zipfile` raises rather than returning when it has none: a
# `NotImplementedError` for a method it cannot decompress at all, and, for one it
# will attempt, an `OSError` from the decompressor when the bytes turn out not to
# be that either. Neither is a `BadZipFile`, so both travel past every refusal
# here and land as this machine failing on a package that is simply not one this
# format defines.
#
# Our packer writes deflate and nothing else. Stored is admitted alongside it
# because an archive written by anything else may hold its entries uncompressed,
# and that is a package this reader reads perfectly well — a rule admitting only
# what we write would turn away a sound one.
SUPPORTED_COMPRESSION = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})

# General purpose bits under which `zipfile` will not read a member at all: bit 0
# asks for a password, bit 5 says the content is a patch rather than the file,
# and bit 6 a form of encryption it does not implement.
#
# Written as what is refused rather than what is allowed. Bit 11 above is
# required of a non-ASCII name, and bit 3 says the sizes follow the content
# instead of preceding it, which anything writing an archive in a single pass
# sets legitimately — a rule listing what may be set would refuse both.
ENCRYPTED_FLAG = 0x1
COMPRESSED_PATCH_FLAG = 0x20
STRONG_ENCRYPTION_FLAG = 0x40
UNREADABLE_MEMBER_FLAGS = ENCRYPTED_FLAG | COMPRESSED_PATCH_FLAG | STRONG_ENCRYPTION_FLAG

# What an archive may expand into. The ratio applies to the bytes actually
# received: sizes an archive declares about itself are written by whoever built
# it, so a cap derived from them only ever agrees with them.
MAX_ENTRIES = 2_000
MAX_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_EXPANSION_RATIO = 200
READ_CHUNK_BYTES = 1024 * 1024

# The manifest has no entry of its own in the layout the format allows, and
# only its ``tags``, ``domain`` and ``category`` have a home among the keys that
# layout defines. It rides in ``cls.json`` under a name of our own instead:
# unknown keys there are kept and hashed, so nothing is lost and nothing can be
# edited unnoticed. The three that do have a home are stated in both places —
# the format's keys classify the listing, and this copy rebuilds the item. The
# two are not always the same string: what is stated at the top level is
# normalised for the comparison a filter makes, while this copy stays as the
# author wrote it, because an item is rebuilt from it.
MANIFEST_KEY = "cadless_manifest"


# A receiver refuses a name longer than this, or one that is not a plain
# relative POSIX path. Refusing here names the offending file; refusing there
# fails the upload after the bytes have been sent.
MAX_ENTRY_NAME_LENGTH = 256

# What one segment of that name may be, in the unit a filesystem counts. The
# bound above is the whole name in characters; a filesystem bounds each segment
# between the separators, and it counts bytes. Both numbers were measured rather
# than assumed, and they do not agree: Debian on overlayfs — what the deployment
# image runs — stops at 255 bytes, which is 85 Hangul characters, while macOS
# stops at 255 UTF-16 code units, which is 255 of them. No character is fewer
# bytes in UTF-8 than it is code units in UTF-16, so a segment inside this bound
# is inside both — including after the decomposition HFS+ normalises to, where
# the worst case is a three-byte syllable becoming three units.
#
# Without it a name of 256 characters carries a segment of nearly a thousand
# bytes and passes: the write is then what refuses it, halfway through
# unpacking, as this machine failing rather than as the package being wrong —
# and on one machine and not another, since the two count differently.
MAX_ENTRY_SEGMENT_BYTES = 255

# What the entries a package may carry can take up in its central directory: a
# record is 46 bytes plus the name, and a longer name is refused above. Checked
# before the archive is opened, because opening one builds a ``ZipInfo`` for
# every record in it — several times the received bytes in objects, spent
# *before* ``MAX_ENTRIES`` gets a chance to say no. The slack is for the extra
# and comment fields, which our packer does not write and another might.
#
# The name is bounded in characters and stored as UTF-8, so the room it needs is
# four bytes a character — a bound counted in characters would refuse a package
# of legal names that happen not to be ASCII, which is most of them in some
# languages. The per-part bound does not lower that worst case: a name of
# four-byte characters stays legal by splitting into parts, so the widest name
# still approaches this.
CENTRAL_DIRECTORY_RECORD_BYTES = 46
CENTRAL_DIRECTORY_SLACK_BYTES = 64
MAX_ENTRY_NAME_BYTES = MAX_ENTRY_NAME_LENGTH * 4
MAX_CENTRAL_DIRECTORY_BYTES = MAX_ENTRIES * (
    CENTRAL_DIRECTORY_RECORD_BYTES + MAX_ENTRY_NAME_BYTES + CENTRAL_DIRECTORY_SLACK_BYTES
)

# The end of central directory record: a fixed 22 bytes, last in the file except
# for a comment of up to 0xFFFF. When a value in it will not fit, a zip64 record
# holding the real one sits just ahead of it, behind a 20-byte locator.
EOCD_SIGNATURE = b"PK\x05\x06"
EOCD_BYTES = 22
EOCD_DIRECTORY_SIZE_OFFSET = 12
MAX_ZIP_COMMENT_BYTES = 0xFFFF
ZIP64_EOCD_SIGNATURE = b"PK\x06\x06"
ZIP64_EOCD_BYTES = 56
ZIP64_EOCD_DIRECTORY_SIZE_OFFSET = 40
ZIP64_LOCATOR_SIGNATURE = b"PK\x06\x07"
ZIP64_LOCATOR_BYTES = 20
ZIP64_LOCATOR_OFFSET_FIELD = 8


class PackError(RuntimeError):
    """The item cannot be packed: something the container requires is missing."""


class ClsError(RuntimeError):
    """The package is not one this version can read, so it is not opened.

    Everything reaching the reader is written by someone else — the archive,
    the entry names, and every value in ``cls.json`` — and the code inside runs
    on this machine afterwards. A package that is not exactly what the format
    allows is refused rather than repaired: guessing at what a malformed one
    meant is how the guessing gets exploited.
    """


@dataclass(frozen=True)
class ClosureItem:
    """One item a format-2 package lists: its id, its key, the keys of the items it
    places, and how many bytes its own entries hold."""

    id: str
    key: str
    deps: tuple[str, ...]
    bytes: int

    def entry(self, name: str) -> str:
        """The package entry named ``name`` inside this item's directory."""
        return f"{ITEMS_PREFIX}{self.key}/{name}"


@dataclass(frozen=True)
class ClsPackage:
    """A `.cls` that has been read and found well-formed."""

    entries: Mapping[str, bytes]
    meta: Mapping[str, Any]
    canonical_digest: str
    #: Set only on the package this engine writes to open a closure's root
    #: (``importer.closure_as_item``), never on one read from bytes: its one
    #: step is the kit's flattened script, held to the script's ceiling where a
    #: step a sender brings is held to a step's.
    opening: bool = False

    @property
    def format_version(self) -> int:
        return self.meta["format_version"]

    @property
    def root(self) -> str | None:
        """The key of a closure's root item; ``None`` for a format-1 package."""
        return self.meta.get("root") if self.format_version == CLOSURE_FORMAT else None

    def closure(self) -> tuple[ClosureItem, ...]:
        """A closure's items, each after every item it places; empty for format 1.

        Checked when the package was opened, so this does not refuse.
        """
        return self._closure

    @functools.cached_property
    def _closure(self) -> tuple[ClosureItem, ...]:
        # Worked out once: a package is read-only, and every check of an import
        # walks the listing.
        if self.format_version != CLOSURE_FORMAT:
            return ()
        listed = {item.key: item for item in _listed(self.meta)}
        return tuple(listed[key] for key in closure_order(listed, self.meta["root"]))

    def thin(self) -> tuple[ClosureItem, ...]:
        """The items a closure lists and carries none of the files of, in closure order."""
        return tuple(
            listed for listed in self.closure() if listed.entry(ITEM_DOCUMENT) not in self.entries
        )

    def filled(self, files: Mapping[str, Mapping[str, bytes]]) -> ClsPackage:
        """This package with each item ``files`` names by key carrying those files.

        Its digest stays the one it was read under: what its publisher recorded
        is the package as sent, and what fills it is checked as carried.
        """
        entries = dict(self.entries)
        for key, own in files.items():
            for name, blob in own.items():
                entries[f"{ITEMS_PREFIX}{key}/{name}"] = blob
        return ClsPackage(entries=entries, meta=self.meta, canonical_digest=self.canonical_digest)

    @property
    def manifest(self) -> Mapping[str, Any]:
        """The catalog manifest the package carries, or an empty mapping."""
        carried = self.meta.get(MANIFEST_KEY)
        return carried if isinstance(carried, dict) else {}

    def steps(self) -> dict[str, str]:
        """Every step source. Decoding already succeeded when this was opened."""
        return _decode_steps(self.entries)

    def step_names(self) -> frozenset[str]:
        """The name of every step source :meth:`steps` gives, without reading any."""
        return frozenset(_step_names(self.entries))


@dataclass(frozen=True)
class StepRefusal:
    """One step the code gate would not pass, and why."""

    path: str
    reasons: tuple[str, ...]


def canonical_digest(entries: Mapping[str, bytes]) -> str:
    """Hash the path-sorted manifest of per-entry hashes.

    Each line is ``{sha256}:{path byte length}:{path}\\n``. The length prefix is
    what makes the encoding injective: without it an entry *name* containing a
    newline can render as an additional manifest line, and one package hashes
    identically to a different package with one more entry.

    Sorting is by the entry path, not by the rendered line: the ordering must
    not depend on the content hashes it carries. The key encodes first because
    that is what a receiver sorts, and saying so here means a future name
    normalisation cannot quietly change the order on one side only.
    """
    included = sorted(
        ((name, blob) for name, blob in entries.items() if name not in DIGEST_EXCLUDED),
        key=lambda item: item[0].encode("utf-8"),
    )
    lines = []
    for name, blob in included:
        raw = name.encode("utf-8")
        if not raw:
            # This function's whole job is injectivity; dropping an entry
            # quietly is the last thing it should do.
            raise ValueError("an entry name may not be empty")
        lines.append(b"%s:%d:%s\n" % (hashlib.sha256(blob).hexdigest().encode(), len(raw), raw))
    return hashlib.sha256(b"".join(lines)).hexdigest()


def digest_of(payload: bytes) -> str:
    """The canonical digest of an already-packed `.cls`.

    Read back out of the container rather than remembered from the way in, so
    what is compared against a receiver's value is what the bytes actually
    say — the same thing that receiver reads.
    """
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return canonical_digest(
            {info.filename: archive.read(info) for info in archive.infolist() if not info.is_dir()}
        )


def safe_entry_name(name: str) -> str:
    """Return ``name`` unchanged, or say which file cannot travel.

    These are the format's rules, and one of them is the filesystem's. The
    rest cost the upload if they are left to be checked there; that one costs a
    write that fails partway through, on some machines and not others.
    """
    segments = name.split("/")
    if len(name) > MAX_ENTRY_NAME_LENGTH:
        raise PackError(f"{name!r} is longer than {MAX_ENTRY_NAME_LENGTH} characters")
    for segment in segments:
        # Each segment on its own, and in bytes: a name inside the limit above
        # can still hold one no filesystem will take.
        if len(segment.encode()) > MAX_ENTRY_SEGMENT_BYTES:
            raise PackError(
                f"{name!r} has a segment of {len(segment.encode())} bytes; no segment of "
                f"a name may be over {MAX_ENTRY_SEGMENT_BYTES}"
            )
    if any(character < "\x20" or character == "\x7f" for character in name):
        raise PackError(f"{name!r} contains a control character")
    if "\\" in name or ":" in name or name.startswith("/"):
        raise PackError(f"{name!r} is not a relative POSIX path")
    if any(segment in ("", ".", "..") for segment in segments):
        raise PackError(f"{name!r} contains an empty or traversal segment")
    return name


def read_cls(source: bytes | BinaryIO, *, expected_digest: str | None = None) -> ClsPackage:
    """Open a `.cls` written by someone else, or refuse it.

    ``expected_digest`` is what the publisher recorded when the package was
    published. Checking it here is the only thing that notices an edit made
    afterwards — the upload gate saw the package once, and a package delivered
    by any other route was never seen at all.

    An open file is accepted as well as bytes so that a package arriving over
    the wire never has to be held in memory whole. Bytes are wrapped rather than
    copied — `BytesIO` shares an immutable buffer — so the callers that already
    had the package in hand pay nothing for the widening. The file is left open:
    whoever opened it closes it, and `zipfile` does not close what it was handed.
    """
    fp = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source

    _reject_oversized_directory(fp)
    # Read before the archive is opened, so the reader is never asked where it
    # is while it is working through the directory.
    budget = _budget_for(fp)
    # Both of those left the file wherever their last read stopped. `zipfile`
    # seeks for itself before it reads anything, so this is not what makes it
    # work — it is so that what it does is not the reason it works.
    fp.seek(0)

    try:
        archive = zipfile.ZipFile(fp)
        with archive:
            entries = _read_entries(archive, budget=budget)
    except (zipfile.BadZipFile, UnicodeDecodeError, NotImplementedError) as exc:
        # The decode is the second of those: an entry may flag its name as UTF-8
        # and `zipfile` takes it at its word, so a name that is not raises out of
        # reading rather than out of any rule here. Left out, that leaves the
        # module as this machine failing on a package that is simply wrong,
        # which is the one thing its holder could act on.
        #
        # Reading is inside this rather than after it because a name is written
        # twice — the local header and the central directory — and `zipfile`
        # decodes them in two places: the directory as the archive opens, the
        # local header only when that member is read. Guarding the open alone
        # leaves the second one raising past everything.
        #
        # The `NotImplementedError` is the third of them, and it comes from
        # building the directory rather than from reading anything: `zipfile`
        # refuses a record claiming a zip version past the one it implements,
        # which is again a package this build cannot read rather than a fault
        # here. Safe to catch alongside the others precisely because it is a
        # *sibling* of the refusals below and not an ancestor — both it and
        # `ClsError` derive from `RuntimeError`, so catching one leaves the
        # other untouched.
        #
        # The refusals below are `ClsError`, which is not caught here, so they
        # pass through as themselves. Widening this to `RuntimeError` would
        # swallow them — both `ClsError` and `PackError` derive from it.
        raise ClsError(f"this is not a readable package: {exc}") from exc

    _decode_steps(entries)

    digest = canonical_digest(entries)
    if expected_digest is not None and digest != expected_digest:
        raise ClsError(
            "this package does not match the digest it was published under — "
            f"expected {expected_digest}, got {digest}"
        )
    return ClsPackage(entries=entries, meta=_read_metadata(entries), canonical_digest=digest)


def _reject_oversized_directory(fp: BinaryIO) -> None:
    """Refuse a directory too large to be describing a package of ours.

    Opening the archive builds an object per record, so an archive of three
    hundred thousand empty entries costs six times its own size in memory to
    reject — over a route that takes no credentials, and one the body limit lets
    reach a hundred and twenty-eight megabytes.

    The size is used rather than the count the record also carries: that field is
    sixteen bits and saturates, and either way it is a number chosen by whoever
    built the archive, while `zipfile` reads records until the *bytes* run out.

    What this bounds is the memory, not the entry count. A record is 46 bytes
    plus its name, and the room reserved here assumes names near the longest one
    allowed, stored as UTF-8 — so an archive of nameless records fits about
    twenty-five times ``MAX_ENTRIES`` of them under the same ceiling, and pays
    for that many objects before :func:`_read_entries` counts them. That is a
    fixed price of a few tens of megabytes rather than one that grows with what
    is sent, which is the property worth having; the count itself is still
    enforced afterwards, where it can be read exactly.
    """
    size = _declared_directory_size(fp)
    if size is not None and size > MAX_CENTRAL_DIRECTORY_BYTES:
        raise ClsError(
            f"this package's directory of entries is {size} bytes, more than the "
            f"{MAX_CENTRAL_DIRECTORY_BYTES} that {MAX_ENTRIES} entries can occupy, "
            "so it was not opened"
        )


def _size_of(fp: BinaryIO) -> int:
    """How long the archive is, leaving it open where it was found."""
    here = fp.tell()
    try:
        return fp.seek(0, io.SEEK_END)
    finally:
        fp.seek(here)


def _at(fp: BinaryIO, offset: int, n: int) -> bytes:
    """``payload[offset : offset + n]``, read out of a file rather than sliced.

    Out of range answers empty instead of raising, which is what slicing did
    here before and what the callers are written against: every offset reaching
    this comes from a field the archive chose, and one of them is a full sixty
    four bits wide — a number `seek` would refuse outright rather than shrug at,
    turning a package this module means to refuse into a failure of its own.

    Read to length rather than in one call. A buffered file comes up short only
    at the end, and those are the only ones that reach here today — but the
    reader takes any `BinaryIO` now, and one that answered a partial read would
    make the directory measure *smaller* than it is. Short is the single
    direction this bound must never move in.
    """
    if offset < 0 or offset > _size_of(fp):
        return b""
    fp.seek(offset)
    got = fp.read(n)
    while len(got) < n and (more := fp.read(n - len(got))):
        got += more
    return got


def _declared_directory_size(fp: BinaryIO) -> int | None:
    """How many bytes the archive says its central directory takes, if it says.

    Read only to decide whether opening the archive is worth it, so anything
    unreadable here answers ``None`` and leaves the verdict to `zipfile`, which
    refuses a malformed archive by itself. The last matching record within a
    comment's reach is taken, which is the record CPython reads too — a check
    that read a *different* one could be talked past.
    """
    at = _end_record_at(fp)
    if at is None:
        return None
    start = at + EOCD_DIRECTORY_SIZE_OFFSET
    sizes = [int.from_bytes(_at(fp, start, 4), "little")]
    sizes.extend(_zip64_directory_sizes(fp, at))
    return max(sizes)


def _zip64_directory_sizes(fp: BinaryIO, at: int) -> list[int]:
    """Every size a zip64 record here could be read as giving.

    Such a record is looked for at all whenever its locator is present, rather
    than only when the smaller field is saturated: `zipfile` overwrites the size
    it has already read without asking whether the field it came from was full.

    Two places, because readers disagree about which one holds the record. It
    used to be read at a fixed distance behind the locator; since gh-139700 —
    which landed in 3.14 and was carried back into 3.12.12, 3.13.10 and their
    contemporaries, so the line falls between patch releases rather than
    versions — the reader seeks to the offset the locator *declares* and only
    falls back to the fixed place. An archive can therefore put a modest record
    where one build looks and the real one where another does.

    All of them are returned rather than one, and the caller takes the largest
    it has: this is a bound, and reading the smaller of several candidates is
    how a bound gets walked past.
    """
    locator = at - ZIP64_LOCATOR_BYTES
    if locator < 0 or _at(fp, locator, 4) != ZIP64_LOCATOR_SIGNATURE:
        return []
    start = locator + ZIP64_LOCATOR_OFFSET_FIELD
    declared = int.from_bytes(_at(fp, start, 8), "little")
    # Clamped rather than skipped when it runs off the front: seeking past the
    # start of a `BytesIO` lands on byte zero instead of failing, so a reader
    # asking for a record that far back is handed whatever begins the file.
    candidates = (declared, max(0, locator - ZIP64_EOCD_BYTES))
    return [size for record in candidates if (size := _zip64_size_at(fp, record)) is not None]


def _zip64_size_at(fp: BinaryIO, record: int) -> int | None:
    """The directory size a zip64 record holds, if one starts here at all."""
    if record < 0 or _at(fp, record, 4) != ZIP64_EOCD_SIGNATURE:
        return None
    start = record + ZIP64_EOCD_DIRECTORY_SIZE_OFFSET
    return int.from_bytes(_at(fp, start, 8), "little")


def _end_record_at(fp: BinaryIO) -> int | None:
    """Where the end of central directory record starts, found as CPython finds it.

    Two steps, because `zipfile` has two: a record with no comment sitting
    exactly at the end, and otherwise a search back through a comment's worth of
    bytes for the last one. Both are needed. Searching alone would read a
    different record than the reader that follows, because the record's own
    fields can spell the signature again — a size of 0x06054B50 is a number an
    archive is free to declare — and a check looking at a record nobody opens is
    worse than no check, since it can be aimed.
    """
    size = _size_of(fp)
    if size < EOCD_BYTES:
        return None
    unadorned = size - EOCD_BYTES
    if _at(fp, unadorned, 4) == EOCD_SIGNATURE and _at(fp, size - 2, 2) == b"\x00\x00":
        return unadorned
    # The search runs over the tail rather than the whole file, which is what
    # bounds this read: a comment is sixteen bits long at most, so the window is
    # a fixed sixty four kilobytes however large the package is.
    reach = max(0, size - (MAX_ZIP_COMMENT_BYTES + EOCD_BYTES))
    found = _at(fp, reach, size - reach).rfind(EOCD_SIGNATURE)
    if found < 0:
        # `zipfile` gives up here too, and refuses the archive on its own.
        return None
    at = reach + found
    if size - at < EOCD_BYTES:
        return None
    return at


def _folded(name: str) -> str:
    """The name as a filesystem that ignores case and composition sees it.

    macOS is the one that matters here — it is what this tool runs on, and its
    filesystem compares names with case and Unicode composition folded away, so
    two entries differing only in those are one file. Written in the order the
    directory lists them, the survivor takes its name from the first and its
    bytes from the last: both chosen by whoever built the archive, and the
    result is not what the digest was taken over.

    Folded after casefolding as well as before, because casefolding a composed
    character can leave a decomposed one.

    Whole names are compared, so two entries under directories that differ only
    this way — ``artifacts/a/x.bin`` beside ``artifacts/A/y.bin`` — are allowed
    and land in one directory. Nothing is lost and nothing is mixed up: both
    files arrive, under the names the manifest reads them back by. It is only
    the tree's spelling that stops matching the package's.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


def _shown(name: str) -> str:
    """A name written so that two of them can be compared by eye.

    The refusal below names both entries, and the pair it exists to catch can be
    two spellings of the same word — composed and decomposed, which print
    identically. Escaping those is the difference between a message that says
    what is wrong and one that appears to name the same file twice.

    `ascii` throughout rather than only for the names that need it: it is what
    `repr` already does for anything inside ASCII, so choosing between them
    would be a branch that cannot be observed.
    """
    return ascii(name)


def _enclosing_directories(folded: str) -> list[str]:
    """Every directory the name is written inside, outermost first.

    Folded names, so the answer is what the filesystem will have to make rather
    than what the archive spelled. Segments rather than string prefixes:
    ``artifacts/b.bin`` starts with the same characters as ``artifacts/b`` and
    is not inside it.
    """
    segments = folded.split("/")
    return ["/".join(segments[:depth]) for depth in range(1, len(segments))]


def _cannot_both_be_written(file_name: str, inner_name: str) -> str:
    """Why a pair of names has no tree that holds both.

    Both are named because either one can be the one to change, and the message
    is all its holder gets — the endpoint hands this text straight on.
    """
    return (
        f"{_shown(file_name)} is a file and {_shown(inner_name)} is inside it, so they "
        "cannot both be written and this package was not opened"
    )


def _decode_steps(entries: Mapping[str, bytes]) -> dict[str, str]:
    """Read every step as text, or refuse the package.

    Done while opening rather than when the gate asks: a step that cannot be
    decoded is one that cannot be checked, and that is not the same as one that
    passed. Selecting on a lowercase `.py` suffix would miss `02.PY` on a
    case-insensitive filesystem, where a runner globbing `steps/*.py` still
    finds it — so everything under the prefix is taken.
    """
    sources = {}
    for name in _step_names(entries):
        try:
            sources[name] = entries[name].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ClsError(f"{name!r} is not valid utf-8, so it cannot be checked") from exc
    return sources


def _step_names(entries: Mapping[str, bytes]) -> list[str]:
    """Which entries are step sources, read off their names alone: everything
    under `steps/`, and everything under an item's own `steps/`. Which of those a
    format allows is the layout's question, asked once the format is known."""
    return [name for name in entries if name.startswith(STEPS_PREFIX) or _in_item_steps(name)]


def _in_item_steps(name: str) -> bool:
    segments = name.split("/")
    return (
        len(segments) > 3
        and f"{segments[0]}/" == ITEMS_PREFIX
        and f"{segments[2]}/" == STEPS_PREFIX
    )


def _budget_for(fp: BinaryIO) -> int:
    """How many bytes this archive is allowed to expand into."""
    return min(MAX_UNCOMPRESSED_BYTES, _size_of(fp) * MAX_EXPANSION_RATIO)


def _read_entries(archive: zipfile.ZipFile, *, budget: int) -> dict[str, bytes]:
    infos = archive.infolist()
    if len(infos) > MAX_ENTRIES:
        raise ClsError(f"this package has {len(infos)} entries; the limit is {MAX_ENTRIES}")

    # Names first, bytes second. Every name in the package is checked against
    # every other before a single member is decompressed, so a package refused
    # for its names costs only its names — and the entries that would have been
    # read before the offending one are no longer read at all.
    members: dict[str, zipfile.ZipInfo] = {}
    by_folded_name: dict[str, str] = {}
    names: list[str] = []
    for info in infos:
        # Before the is-a-directory skip below, which reads the same overridable
        # name: an override ending in a separator would otherwise pose as a
        # directory and miss every check under it while its content still ships.
        _reject_ambiguous_name(info)
        try:
            # The same name rules the packer applies. Re-raised as a read error
            # because which side is at fault differs: there it is our item that
            # cannot travel, here it is their package that cannot be opened.
            safe_entry_name(info.filename.rstrip("/"))
        except PackError as exc:
            raise ClsError(str(exc)) from exc
        _reject_unknown_layout(info.filename)
        names.append(info.filename)
        if info.is_dir():
            continue
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ClsError(f"{info.filename!r} is a symlink entry, which is not stored")
        _reject_unreadable_member(info)
        if info.filename in members:
            raise ClsError(
                f"{info.filename!r} is a duplicate entry, so this package was not opened"
            )
        # A package that cannot be written out as it was checked is refused
        # whatever it holds.
        folded = _folded(info.filename)
        if folded in by_folded_name:
            raise ClsError(
                f"{_shown(info.filename)} and {_shown(by_folded_name[folded])} cannot be "
                "told apart by every filesystem this package may be written to, so it was "
                "not opened"
            )
        by_folded_name[folded] = info.filename
        members[info.filename] = info

    _reject_a_directory_a_file_already_holds(by_folded_name)

    # `cls.json` is read before anything else, and alone: which layout the rest
    # may have depends on the format it states, and the rest is then refused on
    # its names before any of it is decompressed. One that cannot be read here
    # is refused by `_read_metadata`, with the rest read as before.
    entries: dict[str, bytes] = {}
    remaining = budget
    if META_NAME in members:
        meta = _read_member(
            archive,
            members[META_NAME],
            remaining=min(remaining, MAX_META_BYTES),
            overrun=f"{META_NAME} is larger than {MAX_META_BYTES} bytes, so this package "
            "was not opened",
        )
        remaining -= len(meta)
        entries[META_NAME] = meta
        _reject_layout_of_format(names, _declared_format(meta))
    for name, info in members.items():
        if name in entries:
            continue
        blob = _read_member(archive, info, remaining=remaining)
        remaining -= len(blob)
        entries[name] = blob
    return entries


def _declared_format(meta: bytes) -> int | None:
    """The format `cls.json` states, or ``None`` where it states none that can be read."""
    try:
        document = json.loads(meta)
    except (ValueError, RecursionError):
        return None
    version = document.get("format_version") if isinstance(document, dict) else None
    return version if isinstance(version, int) and not isinstance(version, bool) else None


def _reject_layout_of_format(names: list[str], version: int | None) -> None:
    """Refuse an entry the stated format does not allow, on its name alone.

    Format 1 has no `items/`, directory entries included. Format 2 has nothing at
    the top but `cls.json` and `checksums`, no directory outside `items/`, and
    each file under `items/` in one of an item's three places.
    """
    if version == FORMAT_ONE:
        for name in names:
            if name.startswith(ITEMS_PREFIX):
                raise ClsError(
                    f"a format {version} package carries no {ITEMS_PREFIX}, so {name!r} was "
                    "refused and this package was not opened"
                )
    elif version == CLOSURE_FORMAT:
        if SIGNATURE_NAME in names:
            raise ClsError(
                "this format 2 package carries a signature, and signatures are defined for "
                "format 1 packages only, so it was not opened"
            )
        for name in names:
            if name in CLOSURE_TOP_LEVEL:
                continue
            if name.endswith("/"):
                if not name.startswith(ITEMS_PREFIX):
                    raise ClsError(f"{name!r} is outside the format 2 layout")
                continue
            _item_entry(name)


def _reject_a_directory_a_file_already_holds(by_folded_name: Mapping[str, str]) -> None:
    """Refuse a package that no tree can hold.

    Whole names are compared as they arrive, so a name that is not another
    entry's name but *is* the directory that entry sits in gets that far
    untouched — and one of the two is then impossible to write: a `mkdir` onto
    a file, or a write onto a directory. Left to the write it surfaces halfway
    through unpacking, as this machine failing rather than as the package being
    wrong, which is the one thing its holder could act on.

    Asked once over the finished set rather than as each name arrives, because
    the question is symmetric and the answer must not depend on which of the
    two the directory happens to list first. Only the names are held; the
    directories they imply are walked and dropped, so the cost of asking does
    not grow with how deeply a package nests.
    """
    for folded, name in by_folded_name.items():
        for directory in _enclosing_directories(folded):
            holder = by_folded_name.get(directory)
            if holder is not None:
                raise ClsError(_cannot_both_be_written(holder, name))


def _read_member(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, *, remaining: int, overrun: str | None = None
) -> bytes:
    """Read one entry within the bytes still available.

    Read in chunks against a running budget rather than asking for the declared
    size: that size is written by whoever built the archive, and a single read
    of it would materialise the whole expansion before anyone checked it.

    Three ways a member can fail to be read, none of them a `BadZipFile` and all
    of them the package being wrong. What they have in common is that the
    directory does not say so: unlike a compression method or an encryption bit,
    these are only found by going to where the entry claims its bytes are — which
    is why these refusals are here rather than beside the others.

    - Bytes that are not the deflate stream they are stored as raise out of
      `zlib` while decompressing.
    - An entry whose data would begin past the end of the file reads nothing
      where the bytes should be, and `zipfile` raises a bare `EOFError`.
    - An entry whose recorded position lands before the start of the file — an
      archive can move every position at once by misdeclaring where its
      directory begins — makes `zipfile` seek to a negative offset, which the
      buffer refuses with `ValueError`.

    Enumerated rather than caught wholesale. `ClsError` derives from
    `RuntimeError` and none of these three do, so the budget refusal raised
    inside this block still passes through as itself; a net wide enough to take
    that would report a zip bomb as bytes that would not decompress.
    """
    chunks: list[bytes] = []
    left = remaining
    try:
        with archive.open(info) as handle:
            while chunk := handle.read(min(READ_CHUNK_BYTES, left + 1)):
                left -= len(chunk)
                if left < 0:
                    raise ClsError(
                        overrun or "this package expands far beyond its size and was not opened"
                    )
                chunks.append(chunk)
    except zlib.error as exc:
        raise ClsError(
            f"{info.filename!r} does not decompress, so this package was not opened: {exc}"
        ) from exc
    except (EOFError, ValueError) as exc:
        # Said without quoting the exception: an `EOFError` from here carries no
        # message at all, and a negative seek reports an offset that means
        # nothing to whoever holds the package.
        raise ClsError(
            f"{info.filename!r} does not lie where the package says it does, "
            "so this package was not opened"
        ) from exc
    return b"".join(chunks)


def _reject_unreadable_member(info: zipfile.ZipInfo) -> None:
    """Refuse a member that opening would raise on rather than return.

    Asked from the directory, beside the other checks, rather than left to the
    read: `zipfile` decides both of these from the same two fields, so the answer
    here is the answer there — and a package refused on them costs only its
    names, like every other refusal in this loop.

    Left to the read, either one surfaces as `NotImplementedError` or
    `RuntimeError`, neither of which is a `BadZipFile`. They pass the reader's
    own refusals untouched and reach the endpoint as this machine having failed,
    when what is wrong is a package its holder could repack.
    """
    if info.compress_type not in SUPPORTED_COMPRESSION:
        # Named from `zipfile`'s own table where it knows the number, because the
        # message is what its holder repacks from and "implode" is actionable
        # where "method 6" is a search away. The number is kept for the methods
        # the table has never heard of.
        #
        # Reached for defensively: the table is not in that module's `__all__`,
        # and this is the one line in the reader where an `AttributeError` would
        # land as the machine failing on the very path that exists to stop
        # exactly that.
        names = getattr(zipfile, "compressor_names", {})
        method = names.get(info.compress_type, f"method {info.compress_type}")
        raise ClsError(
            f"{info.filename!r} is compressed with {method}, which is not one this format "
            "is written with, so this package was not opened"
        )
    if info.flag_bits & UNREADABLE_MEMBER_FLAGS:
        stored_as = (
            "stored as a patch rather than as the file itself"
            if info.flag_bits & COMPRESSED_PATCH_FLAG
            else "encrypted"
        )
        raise ClsError(f"{info.filename!r} is {stored_as}, so this package was not opened")


def _reject_ambiguous_name(info: zipfile.ZipInfo) -> None:
    """The name acted on has to be the name every other reader sees.

    CPython lets an archive override an entry's name through the optional
    0x7075 extra field, and separately rewrites it while sanitising. Either way
    it stops matching the central directory — so an entry can be checked as one
    file and unpack as another, and the digest names a different payload per
    reader.
    """
    if info.filename != info.orig_filename:
        raise ClsError(
            f"{info.orig_filename!r} reads as {info.filename!r}; "
            "a package whose names disagree with its directory is not opened"
        )
    if not info.orig_filename.isascii() and not info.flag_bits & UTF8_NAME_FLAG:
        raise ClsError(f"{info.orig_filename!r} does not declare its name as UTF-8")


def _reject_unknown_layout(name: str) -> None:
    if name in ALLOWED_TOP_LEVEL or name.startswith(ALLOWED_PREFIXES):
        return
    raise ClsError(f"{name!r} is outside the .cls layout, so this package was not opened")


def _read_metadata(entries: Mapping[str, bytes]) -> dict[str, Any]:
    raw = entries.get(META_NAME)
    if raw is None:
        raise ClsError(f"this package has no {META_NAME}")
    try:
        document = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        # ValueError covers malformed JSON and CPython's cap on integer-literal
        # digits; deeply nested containers raise RecursionError instead. All of
        # them are an untrusted document being wrong.
        raise ClsError(f"{META_NAME} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ClsError(f"{META_NAME} must be a JSON object")

    version = document.get("format_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ClsError(f"{META_NAME} has no usable format_version")
    if version not in SUPPORTED_FORMAT_VERSIONS:
        raise ClsError(
            f"this package declares format_version {version}, which this version cannot read"
        )
    for field in ("content_version", "license"):
        value = document.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ClsError(f"{META_NAME} has no {field}")
    if version == CLOSURE_FORMAT:
        _check_closure_layout(entries, document)

    # Unknown keys are kept: the format may grow fields this version has no
    # opinion about, and they are inside the digest — dropping them would lose
    # data the publisher shipped deliberately.
    return document


def _check_closure_layout(entries: Mapping[str, bytes], document: Mapping[str, Any]) -> None:
    """Refuse a format-2 package whose entries or listing do not describe one closure.

    Every entry is `cls.json`, `checksums`, or one of a listed item's own: its
    document, its recipe, or a file under its `artifacts/`. Every listed item that
    carries any entry has a document, and its stated bytes are what its own
    entries hold; one that carries none is named by its key alone (a thin
    package's), and its stated bytes are not checked: the files that fill it
    are weighed as they arrive, each to its cap
    (:func:`cadless.catalog.importer.fill_thin`).
    Every key an item places is listed, no item places itself however far down,
    and every item is reached from the root.
    """
    listed = {item.key: item for item in _listed(document)}
    own: dict[str, int] = dict.fromkeys(listed, 0)
    carried: set[str] = set()
    for name, blob in entries.items():
        if name in CLOSURE_TOP_LEVEL:
            continue
        key = _item_entry(name)
        if key not in listed:
            raise ClsError(
                f"{name!r} belongs to no item {META_NAME} lists, so this package was not opened"
            )
        own[key] += len(blob)
        carried.add(key)
    for item in listed.values():
        if item.key not in carried:
            continue
        if item.entry(ITEM_DOCUMENT) not in entries:
            raise ClsError(f"item {item.key} is listed and carries no {ITEM_DOCUMENT}")
        if own[item.key] != item.bytes:
            raise ClsError(
                f"item {item.key} states {item.bytes} bytes, and its own entries hold "
                f"{own[item.key]}"
            )
    try:
        closure_order(listed, document.get("root"))
    except ValueError as exc:
        raise ClsError(f"this package is not one closure: {exc}") from exc


def _item_entry(name: str) -> str:
    """The key of the item an entry under `items/` belongs to, or refuse the entry."""
    segments = name.split("/")
    if f"{segments[0]}/" != ITEMS_PREFIX or len(segments) < 3 or not KEY_SHAPE.match(segments[1]):
        raise ClsError(f"{name!r} is outside the format 2 layout, so this package was not opened")
    inner = "/".join(segments[2:])
    if inner in (ITEM_DOCUMENT, ITEM_RECIPE) or inner.startswith(ITEM_ARTIFACTS_PREFIX):
        return segments[1]
    raise ClsError(f"{name!r} is outside the format 2 layout, so this package was not opened")


def _listed(document: Mapping[str, Any]) -> list[ClosureItem]:
    """A closure's listing, each item checked for shape; refused as a `ClsError`."""
    root = document.get("root")
    if not isinstance(root, str) or not KEY_SHAPE.match(root):
        raise ClsError(f"{META_NAME} names no root key")
    raw = document.get("items")
    if not isinstance(raw, list) or not raw:
        raise ClsError(f"{META_NAME} lists no items")
    if len(raw) > MAX_CLOSURE_ITEMS:
        raise ClsError(
            f"{META_NAME} lists {len(raw)} items, and a package carries at most {MAX_CLOSURE_ITEMS}"
        )
    found: list[ClosureItem] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict) or set(entry) != CLOSURE_ITEM_FIELDS:
            raise ClsError(
                f"each item {META_NAME} lists is an object of exactly {sorted(CLOSURE_ITEM_FIELDS)}"
            )
        key, item_id, deps, size = entry["key"], entry["id"], entry["deps"], entry["bytes"]
        if not isinstance(key, str) or not KEY_SHAPE.match(key):
            raise ClsError(f"{META_NAME} lists an item whose key is not 64 lowercase hex digits")
        if key in seen:
            raise ClsError(f"{META_NAME} lists item {key} twice")
        seen.add(key)
        if not isinstance(item_id, str) or not item_id.strip():
            raise ClsError(f"{META_NAME} lists item {key} with no id")
        if isinstance(deps, list) and len(deps) > MAX_ITEM_DEPS:
            raise ClsError(f"item {key} lists more than {MAX_ITEM_DEPS} deps")
        if not isinstance(deps, list) or not all(
            isinstance(dep, str) and KEY_SHAPE.match(dep) for dep in deps
        ):
            raise ClsError(f"item {key}'s deps are not a list of keys")
        if len(set(deps)) != len(deps):
            raise ClsError(f"item {key} lists one of its deps twice")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ClsError(f"item {key}'s bytes are not a count of bytes")
        found.append(ClosureItem(id=item_id, key=key, deps=tuple(deps), bytes=size))
    return found


def closure_order(listed: Mapping[str, Any], root: object) -> list[str]:
    """Every key of ``listed`` (key -> anything with ``deps``), each after its deps.

    Raises ``ValueError`` for a root that is not listed, a dep that is not, a cycle,
    and an item the root does not reach: each makes the listing something other
    than the closure of one root. Walked without recursion, so how deep a tree
    nests costs no stack.
    """
    if root not in listed:
        raise ValueError(f"the root {root!r} is not among the items listed")
    order: list[str] = []
    done: set[str] = set()
    on_path: set[str] = set()
    stack: list[tuple[str, int]] = [(root, 0)]
    on_path.add(root)
    while stack:
        key, at = stack.pop()
        deps = listed[key].deps
        if at < len(deps):
            stack.append((key, at + 1))
            dep = deps[at]
            if dep not in listed:
                raise ValueError(f"item {key} depends on {dep}, which the package does not carry")
            if dep in on_path:
                raise ValueError(f"item {dep} depends on itself through {key}")
            if dep not in done:
                on_path.add(dep)
                stack.append((dep, 0))
            continue
        on_path.discard(key)
        if key not in done:
            done.add(key)
            order.append(key)
    unreached = sorted(set(listed) - done)
    if unreached:
        raise ValueError(f"item {unreached[0]} is listed and the root does not reach it")
    return order


def pack_closure(
    documents: list[Mapping[str, Any]],
    root: str,
    *,
    meta: Mapping[str, Any],
    artifacts: Mapping[str, Mapping[str, bytes]] | None = None,
    thin: Collection[str] = (),
) -> bytes:
    """A format-2 package of ``documents``, the closure of the item keyed ``root``.

    Each document is a schema-2 item carrying its own key; a solid's recipe is
    written beside it as `steps/recipe.py`. ``artifacts`` gives, by key, files to
    carry under an item's `artifacts/`. Each item keyed in ``thin`` is listed, with
    the bytes its files hold, and carries none of them. ``meta`` is the rest of `cls.json`, with a
    `content_version` and a `license`; the format, the root and the listing are
    this writer's.

    Raises :class:`PackError` for a document whose key is not its own, an item
    listed twice, a set of documents that is not the closure of ``root``, and a
    name the format does not allow. What the item model would refuse is the
    reader's to refuse: this only lays out the container.
    """
    entries: dict[str, bytes] = {}
    listed: dict[str, ClosureItem] = {}
    for document in documents:
        key = document.get("key")
        try:
            computed = item_key(document)
        except ItemKeyError as exc:
            raise PackError(f"an item document cannot be keyed: {exc}") from exc
        if key != computed:
            raise PackError(
                f"item {document.get('id')!r} states key {key!r}; it keys as {computed}"
            )
        if key in listed:
            raise PackError(f"item {key} is given twice")
        body = document.get("body") or {}
        own = {f"{ITEMS_PREFIX}{key}/{ITEM_DOCUMENT}": document_bytes(document)}
        if body.get("kind") == "solid":
            own[f"{ITEMS_PREFIX}{key}/{ITEM_RECIPE}"] = str(body.get("recipe", "")).encode("utf-8")
        for name, blob in (artifacts or {}).get(key, {}).items():
            own[safe_entry_name(f"{ITEMS_PREFIX}{key}/{ITEM_ARTIFACTS_PREFIX}{name}")] = blob
        try:
            deps = tuple(dict.fromkeys(m["ref"]["key"] for m in body.get("members", [])))
        except (KeyError, TypeError, AttributeError) as exc:
            raise PackError(f"item {key} places a member with no reference key") from exc
        listed[key] = ClosureItem(
            id=str(document.get("id")), key=key, deps=deps, bytes=sum(map(len, own.values()))
        )
        if key not in thin:
            entries.update(own)
    try:
        order = closure_order(listed, root)
    except ValueError as exc:
        raise PackError(f"these items are not one closure: {exc}") from exc
    entries[META_NAME] = json.dumps(
        {
            **meta,
            "format_version": CLOSURE_FORMAT,
            "root": root,
            "items": [
                {
                    "id": listed[k].id,
                    "key": k,
                    "deps": list(listed[k].deps),
                    "bytes": listed[k].bytes,
                }
                for k in order
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return zipped(entries)


# A package written twice is the same bytes, so zip's times cannot come from the
# clock; 1980 is the earliest one can express.
_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)


def document_bytes(document: Mapping[str, Any]) -> bytes:
    """``document`` in the one form an item document is written in: compact UTF-8,
    keys sorted, no constant JSON has no word for. What a package carries and what
    the store keeps are both this, so neither keeps bytes the key was not read
    from. Compact, because indentation grows with nesting and would take a
    document written back out past the size it was read in under."""
    return json.dumps(
        document, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def read_document(raw: bytes) -> Any:
    """``raw`` read as an item document, strictly, or ``ValueError`` naming why.

    UTF-8 with no byte order mark, every name in an object once, and no
    ``NaN`` or ``Infinity``. A reader that let any of those through would key one
    document and a second reader, or the store, would read another: the last of
    two equal names wins in one reader and the first in the next, and a byte
    order mark or another encoding is read by some and refused by others.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"an item document is UTF-8, and this is not: {exc}") from exc
    if text.startswith(_BYTE_ORDER_MARK):
        raise ValueError("an item document does not start with a byte order mark")
    return json.loads(text, object_pairs_hook=_once_each, parse_constant=_no_constant)


_BYTE_ORDER_MARK = "\ufeff"


def _once_each(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, value in pairs:
        if name in found:
            raise ValueError(f"an item document names {name!r} twice in one object")
        found[name] = value
    return found


def _no_constant(constant: str) -> Any:
    raise ValueError(f"an item document holds {constant}, which is not a JSON number")


def zipped(entries: Mapping[str, bytes]) -> bytes:
    """``entries`` as a zip, in name order, deflated, each name checked as the reader checks it."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name in sorted(entries):
            info = zipfile.ZipInfo(safe_entry_name(name), _FIXED_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            out.writestr(info, entries[name])
    return buffer.getvalue()


def verify_steps(package: ClsPackage) -> list[StepRefusal]:
    """Run the code gate over every step, before any of it is executed.

    The same check an upload gate runs, for the reason that gate running it is
    not enough: it saw the package once, and this one
    may have been edited since or never have been through it at all. The threat
    lands here — this is the machine that runs the code. A step whose ``params``
    block a version could not record is refused here too, which the gate does
    not ask.
    """
    refused = []
    for path, source in sorted(package.steps().items()):
        reasons = list(validate_code(source).reasons)
        # Beside the gate rather than in it, as the pipeline asks it: a block a
        # version cannot record or give back builds, and then fails the import,
        # or is read back as something else.
        unrecorded = unrecordable(extract_params(source))
        if unrecorded is not None:
            reasons.append(unrecorded)
        if reasons:
            refused.append(StepRefusal(path=path, reasons=tuple(reasons)))
    return refused
