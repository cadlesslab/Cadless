"""Persistence layer: SQLite metadata + filesystem artifact blobs.

Pure storage — no FastAPI/web imports. Projects own script versions; versions own
artifacts (STEP/GLB) whose bytes live on disk under ``artifacts_dir/<version_id>/``.
The parametric script is the source of truth, so every generation/edit is a
re-runnable version.

Contract (consumed by the API issues):
  Projects:  create_project, list_projects, get_project, rename_project, delete_project
  Versions:  add_version, list_versions, get_version, set_current_version
  Artifacts: add_artifact, list_artifacts, get_artifact, get_artifact_part
             (+ version_artifact_dir)
  Chat:      get_or_create_session, add_message, update_message, list_messages
             (messages carry an optional neutral ContentBlock list via blocks_json)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import shutil
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import aiosqlite
from pydantic import ValidationError

from cadless.assembly_tree import MAX_DEPTH, MAX_PARTS, parts_record
from cadless.catalog.item import Interface
from cadless.catalog.pack import KEY_SHAPE
from cadless.config import Settings, settings
from cadless.find_item import (
    MOST_NODES_SCANNED,
    Candidate,
    FoundItem,
    InterfaceQuery,
    ItemsFound,
    ItemSource,
    answers,
)
from cadless.held_files import copy_new, held_dir
from cadless.identity import (
    LOCAL,
    SYSTEM_KEY,
    UNSCOPED,
    Owner,
    acting_owner,
    visible_owners,
    writable_owners,
)
from cadless.llm.types import ContentBlock

if TYPE_CHECKING:
    from cadless.node_tree import Node, Rekeyed
    from cadless.solid_store import SolidStore, Stored
    from cadless.worker import ExecResult

logger = logging.getLogger(__name__)

# Host parameters per statement stay well under the lowest SQLite build cap (999).
_SQL_IN_CHUNK = 500

#: How far down, and over how many nodes, a version's tree is read: no build
#: nests deeper than its members may, nor makes more nodes than its parts and
#: the members nodes that place them.
_TREE_DEPTH = MAX_DEPTH + 1
_TREE_NODES = 3 * MAX_PARTS

#: How a version is named as the holder of the node its build is: this, then its id.
_VERSION_HOLDER = "version:"
#: The name a members node's merged coarse mesh's blob row is filed under, beside
#: its key and kind; the mark of a merge refused begins with it too. Named here,
#: where the rows are counted, for the solid store that writes them.
MERGED_LOD = "lod=2;merged"

#: Nodes a search parses and matches in one trip off the event loop.
_FIND_BATCH = 100

#: The most a node's recorded interface may take, written: a search parses every
#: one it examines, so an interface's size is a search's cost.
MOST_INTERFACE_BYTES = 64 * 1024

# Publishing a project somewhere used to be this engine's own business, and its
# two columns sat on `projects`. The capability belongs to whichever build
# implements it, and this is the key the old values are carried forward under so
# that build can find them — the capability's name, not any particular
# implementation's. Named here because a migration is about the past by
# definition; nothing outside `_carry_publish_forward` uses it.
LEGACY_PUBLISH_PLUGIN = "publish"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    current_version_id INTEGER,
    branched_from_version_id INTEGER,
    derived_from_project_id INTEGER,
    catalog_item_id TEXT,
    owner TEXT
);
CREATE TABLE IF NOT EXISTS project_plugin_data (
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    plugin TEXT NOT NULL,
    data_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (project_id, plugin)
);
CREATE TABLE IF NOT EXISTS script_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    prompt TEXT NOT NULL,
    code TEXT,
    ok INTEGER NOT NULL,
    error TEXT,
    volume REAL,
    bbox_json TEXT,
    parameters_json TEXT,
    parent_version_id INTEGER,
    candidate_of_version_id INTEGER,
    plan_step INTEGER,
    built_as_assembly INTEGER,
    parts_json TEXT,
    created_at TEXT NOT NULL,
    root_key TEXT,
    unverified_copy INTEGER,
    export_scale REAL,
    from_tree INTEGER,
    steps_json TEXT
);
CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_id INTEGER NOT NULL REFERENCES script_versions(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    part INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS chat_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL UNIQUE REFERENCES projects(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    blocks_json TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    error TEXT,
    version_id INTEGER REFERENCES script_versions(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session_seq
    ON chat_messages(session_id, seq);
CREATE TABLE IF NOT EXISTS kb_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nl_intent TEXT NOT NULL,
    code TEXT NOT NULL,
    params_json TEXT,
    signature_json TEXT,
    provenance_json TEXT,
    embedding_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    owner TEXT
);
CREATE TABLE IF NOT EXISTS nodes (
    key TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('solid', 'members', 'opaque')),
    doc_json TEXT NOT NULL,
    recipe TEXT,
    params_json TEXT,
    interface_json TEXT,
    volume REAL,
    bbox_json TEXT,
    created_at TEXT NOT NULL,
    used_at TEXT
);
CREATE TABLE IF NOT EXISTS node_members (
    parent_key TEXT NOT NULL REFERENCES nodes(key) ON DELETE CASCADE,
    name TEXT NOT NULL,
    child_key TEXT NOT NULL REFERENCES nodes(key),
    placement_json TEXT NOT NULL,
    PRIMARY KEY (parent_key, name)
);
CREATE INDEX IF NOT EXISTS idx_node_members_child ON node_members(child_key);
CREATE TABLE IF NOT EXISTS store_identity (
    only INTEGER PRIMARY KEY CHECK (only = 1),
    id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS blobs (
    key TEXT NOT NULL REFERENCES nodes(key) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    lod TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    PRIMARY KEY (key, kind, lod)
);
CREATE TABLE IF NOT EXISTS node_owners (
    key TEXT NOT NULL REFERENCES nodes(key) ON DELETE CASCADE,
    owner TEXT NOT NULL,
    PRIMARY KEY (key, owner)
);
CREATE INDEX IF NOT EXISTS idx_node_owners_owner ON node_owners(owner);
CREATE TABLE IF NOT EXISTS imported_holds (
    key TEXT NOT NULL,
    owner TEXT NOT NULL,
    bytes INTEGER NOT NULL,
    PRIMARY KEY (owner, key)
);
CREATE INDEX IF NOT EXISTS idx_imported_holds_key ON imported_holds(key);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors, in ``[-1.0, 1.0]``.

    Pure (no I/O) so the brute-force KB ranking math is unit-testable on its own.
    A zero-magnitude vector yields ``0.0`` rather than dividing by zero.
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _owner_sql(
    owner: Owner, column: str = "projects.owner", *, write: bool = False
) -> tuple[str, tuple[str, ...]]:
    """A SQL predicate restricting ``column`` to what ``owner`` may reach.

    ``write=True`` asks the narrower question. Reading the build's rows is why a
    bundled catalogue item appears for everybody; writing them is a different
    act, and one predicate answering both would let any principal rename or
    delete what every other principal reads.

    Returns ``"1"`` for an engine-internal caller, so one query text serves both
    cases and no call site has to branch on whether it is scoped. The rules
    themselves live in :func:`cadless.identity.visible_owners` and
    :func:`cadless.identity.writable_owners` and are only *rendered* here — a
    query that spelled one out for itself would be a second copy to keep in
    step, and the failure mode of a copy drifting is one principal reaching
    another's rows.

    ``column`` is never caller-supplied. It is a literal at each call site
    naming which table's owner column this predicate is being pasted beside,
    which is what lets a query reach ownership through a join.
    """
    allowed = writable_owners(owner) if write else visible_owners(owner)
    if allowed is None:
        return "1", ()
    placeholders = ",".join("?" * len(allowed))
    return f"{column} IN ({placeholders})", allowed


#: The most catalog items a lookup by key reads of the projects holding a node.
#: Bounded, and failing closed: a node held only by more previews than this is
#: refused, though a holder past them might be no preview.
_MOST_HOLDING_ITEMS = 64


def _readable_through(owner: Owner, holder: str) -> tuple[str, tuple]:
    """The joins from the ``node_owners`` row aliased ``holder`` to a version ``v`` it
    holds the node through and that version's project ``p``, which ``owner`` may read;
    and their parameters, in the order the joins name them.

    The one spelling of "a node this owner can read", so the routes that answer
    by it cannot drift apart. The version is found by the id the holder names,
    by its primary key, and the holder is then compared whole against the
    version's own spelling: ``version:07`` or ``version:7abc`` casts to an id it
    does not name, and a holder of any other kind names none.

    ``holder`` is never caller-supplied: a literal alias at each call site.
    """
    pred, params = _owner_sql(owner, "p.owner")
    return (
        f" JOIN script_versions v ON {holder}.owner LIKE ?"
        f" AND v.id = CAST(substr({holder}.owner, ?) AS INTEGER)"
        f" AND {holder}.owner = ? || v.id"
        f" JOIN projects p ON p.id = v.project_id AND {pred}",
        (f"{_VERSION_HOLDER}%", len(_VERSION_HOLDER) + 1, _VERSION_HOLDER, *params),
    )


@dataclass
class Project:
    id: int
    name: str
    created_at: str
    updated_at: str
    current_version_id: int | None
    branched_from_version_id: int | None = None
    # Customize-from-catalog provenance (#22): set on deep clones to the source
    # project's id, so the UI can show "based on <name>" and link back to it.
    derived_from_project_id: int | None = None
    # The catalog item this project was loaded from, and the whole reason the
    # project is read-only. It lives on the row rather than in the sidecar
    # ledger because it is written by the same transaction that creates the
    # project and goes away with it: a file beside the db could be half-written
    # or read as absent, and for as long as it was every catalog item would look
    # like an ordinary editable project. NULL for anything a user made,
    # clones included — which is what makes a clone editable.
    catalog_item_id: str | None = None
    # Who this project belongs to. ``LOCAL.key`` on a build nobody is hosting,
    # a build-supplied principal key where one is, and ``SYSTEM_KEY`` for the
    # bundled catalogue, which every principal reads and none of them edits.
    # Never NULL on a row this engine wrote: a NULL owner is visible to nobody,
    # which is the right way round for a bug but is still a bug — the migration
    # fills any it finds.
    owner: str = LOCAL.key


@dataclass
class ScriptVersion:
    id: int
    project_id: int
    prompt: str
    code: str | None
    ok: bool
    error: str | None
    volume: float | None
    bbox: tuple[float, float, float] | None
    created_at: str
    parameters: dict = field(default_factory=dict)
    parent_version_id: int | None = None
    candidate_of_version_id: int | None = None
    plan_step: int | None = None
    # Whether this version was built as an assembly: its turn asked for one, or it
    # was made from a version that was one. Not the spec itself: which bed and
    # which clearance apply belong to the printer the user owns now, so storing
    # them here would let a version built for a larger bed keep being edited
    # against it after they changed machines.
    built_as_assembly: bool = False
    # The build's parts as its tree named them, one ``{"index", "name", "path",
    # "color"}`` per part in part order; ``None`` where none was recorded.
    parts: list[dict] | None = None
    # The key of the stored solid this version's build is, held for it; ``None``
    # where its build's solid was not stored.
    root_key: str | None = None
    # Whether its files were copied from an item no rebuild vouches for, so they
    # are the package's and not this engine's. ``None`` where an earlier release
    # wrote the version and nothing has settled it yet, which counts as one.
    unverified_copy: bool | None = None
    # The scale a build of its script is made at, script unit to millimetres, and
    # the one its files were exported at when it was made: a script copied from
    # an item written in metres is still in metres. ``None`` where it was not
    # recorded.
    export_scale: float | None = None
    # Whether a change to its tree of nodes wrote it, so its ``code`` is its
    # parent's and does not hold that change: building it from its code, or
    # editing that code, would drop the change.
    from_tree: bool = False


@dataclass
class Artifact:
    id: int
    version_id: int
    kind: str
    path: str
    bytes: int
    #: Which file of its kind this is, numbered from 0 within its version.
    #: A model that fits the printer in one piece is always part 0. Last in the
    #: field order and defaulted, so positional construction stays valid.
    part: int = 0


@dataclass
class ChatSession:
    id: int
    project_id: int
    created_at: str
    updated_at: str


@dataclass
class ChatMessage:
    id: int
    session_id: int
    seq: int
    role: str
    content: str | None
    status: str
    error: str | None
    version_id: int | None
    created_at: str
    blocks: list[ContentBlock] = field(default_factory=list)


@dataclass
class KBEntry:
    """A reusable knowledge-base example.

    Owner-scoped and cross-project: rows are shared across all of one owner's
    projects, and across none of anyone else's. The originating project/version
    live inside ``provenance``, not as a foreign key, so an entry stays
    retrievable after its source project is deleted — which is also why the
    owner is a column here rather than something a join could recover: the
    project it came from may be gone, and the entry is still somebody's.
    """

    id: int
    nl_intent: str
    code: str
    embedding: list[float]
    created_at: str
    params: dict = field(default_factory=dict)
    geometry_signature: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    owner: str = LOCAL.key


class NodeInUse(ValueError):
    """A node is a member of other nodes, which are keyed by it, so it is kept."""

    def __init__(self, key: str, parents: list[str]):
        super().__init__(f"{key} is a member of {', '.join(parents)}")
        self.parents = parents


@dataclass(frozen=True)
class Blob:
    """One file of a stored node: what it is, where under the solid store it sits, and its digest."""

    kind: str
    path: str
    bytes: int
    sha256: str
    lod: str = ""


class EarlierLoads(NamedTuple):
    """What :meth:`Store.take_earlier_load` found of a catalogue item's name: the
    projects shaped as its load, and the local person's other unmarked projects
    of the name, which it passed over."""

    shaped: list[int]
    passed: list[int]


@dataclass(frozen=True)
class StoredNode:
    """A node of the solid store as its rows record it.

    Installation-wide rather than anyone's: a key names content, so two owners
    who build the same leaf hold the one node. Who holds it is in
    :meth:`Store.node_holders`.
    """

    key: str
    kind: str
    doc: dict
    recipe: str | None
    params: dict
    created_at: str
    blobs: tuple[Blob, ...]
    used_at: str | None = None


@dataclass(frozen=True)
class UnheldNode:
    """A node no one holds and no node places: what the store may collect.

    ``bytes`` is what its files take; ``used_at`` is when it was last stored,
    found or read, or when it was made where no use was ever recorded.
    """

    key: str
    bytes: int
    used_at: str


def _blocks_to_json(blocks: list[ContentBlock] | None) -> str | None:
    """Serialize neutral content blocks to a JSON array, or None when empty."""
    if not blocks:
        return None
    return json.dumps([b.model_dump() for b in blocks])


#: Stands in for a stored block this build cannot construct.
UNREADABLE_BLOCK = "[a part of this message cannot be shown by this version]"


def _blocks_from_json(raw: str | None) -> list[ContentBlock]:
    """Parse a stored ``blocks_json`` payload back into content blocks.

    Degrades per block rather than per message. Rows are written by whichever
    engine was running, so an older build reading a newer row can meet a ``kind``
    that is not in its literal. Rebuilding the list strictly would raise for the
    whole message — and since this runs on every ``list_messages``, one such block
    would make the entire session's transcript unreadable rather than just itself.

    The degradation covers a block this build cannot construct. A column that is
    not valid JSON still raises: that is a corrupt row rather than a newer one, and
    substituting a placeholder for it would hide a real fault behind a transcript
    that looks merely abridged.
    """
    if not raw:
        return []
    blocks: list[ContentBlock] = []
    for payload in json.loads(raw):
        try:
            blocks.append(ContentBlock(**payload))
        except (ValidationError, TypeError):
            # TypeError as well as ValidationError: an entry that is not a mapping
            # never reaches pydantic, and letting that one shape through would take
            # the message down by the route this guard exists to close.
            blocks.append(ContentBlock.of_text(UNREADABLE_BLOCK))
    return blocks


#: How old an unreferenced file must be before a sweep will consider it.
#:
#: Not zero, because a run's exports live in this tree without a row for as long
#: as the run takes — minutes, for an agent turn. A day is far longer than any
#: of them and far shorter than litter is worth keeping.
DEFAULT_SWEEP_GRACE_DAYS = 1.0


class ReferencesUnrecognisable(RuntimeError):
    """The rows and the files on disk could not be matched up at all.

    Raised rather than reported, because the two readings of "no row matches
    anything" are "the tree is entirely litter" and "the comparison is broken",
    and only one of them is ever true in practice.
    """


class PieceMissing(RuntimeError):
    """One of several numbered files of a kind is missing, so it cannot be copied whole.

    Raised rather than skipped: each copy is numbered after the ones before it,
    so a copy made without this file would file every later one under the
    number of the one before it, and a model's pieces under its name as well.
    """

    def __init__(self, kind: str, part: int, pieces: int) -> None:
        # Counted from 1 for whoever reads it; ``part`` keeps the stored number.
        super().__init__(f"{kind} file {part + 1} of {pieces} is missing")
        self.kind = kind
        self.part = part
        self.pieces = pieces


def _held_in_pieces(artifacts: Sequence[Artifact]) -> dict[str, int]:
    """How many numbered files each kind is held in, for the kinds held in more than one.

    Any kind, not only the formats a part is exported to: a guide's frames are
    numbered files of their own kind, served by number beside the steps.
    """
    counts: dict[str, int] = {}
    for artifact in artifacts:
        counts[artifact.kind] = counts.get(artifact.kind, 0) + 1
    return {kind: count for kind, count in counts.items() if count > 1}


def _file_key(path: str) -> str:
    """A spelling-independent name for a file, for comparing two of them.

    ``add_artifact`` stores whatever string it was handed, while a sweep walks
    with ``rglob``, so the same file reaches the comparison written two ways —
    ``a/b/../b/c`` and ``a/b/c``, a relative row against an absolute walk.
    Compared as text those are two files, and the one without a row is the one
    that gets deleted.

    It does not make every pair of spellings agree, and the gap is worth naming
    because it is the one that bites. A **relative** row is resolved against the
    *process* working directory, so a database written by a checkout running in
    the repository root and later opened by a container whose ``WORKDIR`` is
    ``/app`` produces keys that match nothing. Normalising cannot fix that —
    the row does not say what it was relative to. :meth:`Store.sweep_orphans`
    catches it downstream instead, by refusing to believe a sweep in which no
    row matched anything at all.

    Case is not folded either. On a case-insensitive filesystem ``model.step``
    and ``Model.STEP`` are one file and two keys. Nothing generates such a pair
    today — every artifact filename comes from code — but a delete mode should
    not be justified by a sentence broader than this one.
    """
    return str(Path(path).resolve())


def _scan(
    artifacts_dir: Path,
    referenced: set[str],
    live_dirs: set[str],
    keep: frozenset[str],
    cutoff: float,
) -> tuple[list[str], int, int]:
    """Walk the tree once and sort it into orphans, matches and everything seen.

    Sync and separate so the caller can hand it to a thread: it is thousands of
    ``stat`` calls, which is more filesystem work than an event loop should do
    inline.

    ``matched`` and ``seen`` come back because the caller needs them to tell
    "nothing is unreferenced" apart from "nothing could be recognised".
    """
    orphans: list[str] = []
    matched = seen = 0
    for f in artifacts_dir.rglob("*"):
        try:
            if not f.is_file():
                continue
            mtime = f.stat().st_mtime
        except OSError:
            # It went while we were looking. The worker writes into this tree
            # from its own container, so a file arriving and leaving mid-walk is
            # ordinary, and one of them must not end the pass.
            continue
        seen += 1
        key = _file_key(str(f))
        if key in referenced:
            matched += 1
            continue
        if f.name in keep and str(Path(key).parent) in live_dirs:
            continue
        if mtime > cutoff:
            continue
        orphans.append(str(f))
    return orphans, matched, seen


def _as_listed(parts: Sequence[dict]) -> list[tuple]:
    """Each part as a version's part list names it: its name, path and colour."""
    return [
        (
            part["name"],
            list(part["path"]),
            None if part.get("color") is None else [float(c) for c in part["color"]],
        )
        for part in parts
    ]


class Store:
    def __init__(
        self,
        db_path: Path | None = None,
        artifacts_dir: Path | None = None,
        config: Settings | None = None,
    ):
        cfg = config or settings
        self.db_path = Path(db_path or cfg.db_path)
        self.artifacts_dir = Path(artifacts_dir or cfg.artifacts_dir)

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        async with self._connect() as db:
            await db.executescript(_SCHEMA)
            await self._migrate(db)
            await db.execute(
                "INSERT OR IGNORE INTO store_identity (only, id) VALUES (1, ?)",
                (uuid.uuid4().hex,),
            )
            await db.commit()

    async def identity(self) -> str:
        """This database's own id, made when it was first set up and kept with it."""
        async with self._connect() as db:
            row = await (await db.execute("SELECT id FROM store_identity")).fetchone()
        return row[0]

    @staticmethod
    async def _migrate(db) -> None:
        """Additive column migrations for databases created before a column existed.

        ``CREATE TABLE IF NOT EXISTS`` never alters an existing table, so columns
        added after first deploy must be back-filled here (idempotent).
        """
        proj_rows = await (await db.execute("PRAGMA table_info(projects)")).fetchall()
        proj_cols = {r["name"] for r in proj_rows}
        if proj_cols and "branched_from_version_id" not in proj_cols:
            await db.execute("ALTER TABLE projects ADD COLUMN branched_from_version_id INTEGER")
        if proj_cols and "derived_from_project_id" not in proj_cols:
            # Customize-from-catalog provenance (#22): the project this one was
            # deep-cloned from (usually a catalog item). NULL for non-clones.
            await db.execute("ALTER TABLE projects ADD COLUMN derived_from_project_id INTEGER")
        if proj_cols and "catalog_item_id" not in proj_cols:
            # Which catalog item this project is. Legacy rows back-fill
            # to NULL here and are filled in from the sidecar ledger at startup —
            # see ``cadless.catalog.loader.backfill_catalog_item_ids``. Until that
            # runs they read as ordinary projects, so the back-fill happens before
            # the first request rather than lazily.
            await db.execute("ALTER TABLE projects ADD COLUMN catalog_item_id TEXT")
        if proj_cols and "owner" not in proj_cols:
            # Who each project belongs to. A database written before this column
            # existed was a single user's by definition, so its rows are theirs
            # — except the catalogue, which came with the build rather than from
            # them. That split is what keeps a bundled item readable after a
            # build starts hosting more than one person.
            await db.execute("ALTER TABLE projects ADD COLUMN owner TEXT")
        # Run on every init() rather than only beside the ALTER, and filtered to
        # NULL so it never re-owns a row. An owner arriving as NULL some other
        # way — a column added by hand, a row written by an older build against
        # a newer file — would otherwise be visible to nobody at all, since the
        # visibility rule matches on equality. Fail-closed is the right way
        # round for a bug, but it is still a bug, and this is where it is fixed
        # instead of being reported as missing projects.
        await db.execute(
            "UPDATE projects SET owner = CASE WHEN catalog_item_id IS NULL THEN ? ELSE ? END "
            "WHERE owner IS NULL",
            (LOCAL.key, SYSTEM_KEY),
        )
        kb_rows = await (await db.execute("PRAGMA table_info(kb_entries)")).fetchall()
        kb_cols = {r["name"] for r in kb_rows}
        if kb_cols and "owner" not in kb_cols:
            # The knowledge base has described itself as account-scoped since it
            # was written, while having no column to scope on. Distilled code is
            # fed back as grounding, so an unscoped table hands one principal's
            # work to the next one to ask a similar question. Legacy rows belong
            # to the single user whose work produced them.
            await db.execute("ALTER TABLE kb_entries ADD COLUMN owner TEXT")
        await db.execute("UPDATE kb_entries SET owner = ? WHERE owner IS NULL", (LOCAL.key,))
        # Publishing used to be this engine's own business, and its two columns
        # sat on `projects`. It belongs to whichever build implements it, so the
        # values move into the per-plugin table and nothing here reads the
        # columns again.
        #
        # Moved, not dropped. This store has only ever added columns, and a drop
        # would rewrite the table under every older deployment to reclaim two
        # nulls — so an old database keeps two columns nobody reads, which costs
        # nothing and cannot fail. A database made after this change never has
        # them at all.
        #
        # `INSERT OR IGNORE` is what makes the move idempotent: the columns stay
        # readable, so this runs again on every `init()`, and a plugin that has
        # since written its own record must not have it replaced by the older
        # one underneath.
        if {"published_slug", "publish_meta_json"} <= proj_cols:
            await _carry_publish_forward(db)
        # One project per catalog item *per owner*, enforced rather than assumed:
        # importing the same item twice is the failure this column exists to
        # prevent, so the db refuses it outright instead of leaving a duplicate
        # for a later query to pick between. Partial, so the NULLs on every
        # ordinary project don't collide. Created after the ALTERs above, which
        # is why it is not in _SCHEMA.
        #
        # It was table-wide until the owner column arrived, and had to stop
        # being: two people importing the same item is not a duplicate, it is
        # two people. The old index is dropped by name rather than left in
        # place, because leaving it would keep enforcing exactly the rule this
        # replaces — the second importer would be refused, and the refusal would
        # look like the item already being held.
        #
        # A downgrade is not a path this supports, the same as the publish
        # carry-forward above: an older build reopening this database recreates
        # the table-wide index, which fails once two owners hold one item, and
        # `init` raises rather than starting.
        await db.execute("DROP INDEX IF EXISTS idx_projects_catalog_item_id")
        await db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_owner_catalog_item_id "
            "ON projects(owner, catalog_item_id) WHERE catalog_item_id IS NOT NULL"
        )
        rows = await (await db.execute("PRAGMA table_info(script_versions)")).fetchall()
        cols = {r["name"] for r in rows}
        if "parameters_json" not in cols:
            await db.execute("ALTER TABLE script_versions ADD COLUMN parameters_json TEXT")
        if "parent_version_id" not in cols:
            await db.execute("ALTER TABLE script_versions ADD COLUMN parent_version_id INTEGER")
        if "candidate_of_version_id" not in cols:
            # Checkpoint racing: non-NULL marks a losing candidate row and
            # points at the winning sibling version it lost to. NULL = a normal/winner
            # version. Additive; legacy rows back-fill to NULL.
            await db.execute(
                "ALTER TABLE script_versions ADD COLUMN candidate_of_version_id INTEGER"
            )
        if "plan_step" not in cols:
            # UI narration: an OPTIONAL pointer to the active plan step
            # (1-based index) at the moment this version's checkpoint was written, so
            # the UI can narrate "rolled back to step N". NULL = no active plan; a
            # lightweight annotation over the existing chain, no new snapshot store.
            await db.execute("ALTER TABLE script_versions ADD COLUMN plan_step INTEGER")
        if "built_as_assembly" not in cols:
            # Whether this version was built as an assembly: its turn asked for
            # one, or it was made from a version that was one. Recorded because
            # the round that needs the answer is a LATER one: an edit, whose own
            # request may arrive with the per-turn option off. NULL on every
            # legacy row and read as False -- "was not asked for" and "was
            # written before we recorded it" take the same branch deliberately,
            # because guessing True would start holding edits to models that
            # never asked to be assemblies to the bed.
            await db.execute("ALTER TABLE script_versions ADD COLUMN built_as_assembly INTEGER")
        if "parts_json" not in cols:
            # Left NULL rather than backfilled: the names are the build's to give.
            await db.execute("ALTER TABLE script_versions ADD COLUMN parts_json TEXT")
        if "root_key" not in cols:
            # The key of the item a version is, once versions are composed of
            # stored solids. NULL on every earlier row: those versions are their
            # code and their files, and nothing of them was stored by key.
            await db.execute("ALTER TABLE script_versions ADD COLUMN root_key TEXT")
        # Forgetting a node clears the root of any version it was: found by index,
        # since a collection forgets many nodes in turn.
        await db.execute(
            "CREATE INDEX IF NOT EXISTS idx_script_versions_root_key ON script_versions(root_key)"
        )
        if "unverified_copy" not in cols:
            # Whether a version holds files copied from an item no rebuild
            # vouches for. NULL on every earlier row: no release before this one
            # recorded which versions a copy made, so each is settled by
            # `settle_copies`, which reads them as unverified until it has. A
            # version of a project nothing was copied or branched from is the
            # engine's own build, settled here.
            await db.execute("ALTER TABLE script_versions ADD COLUMN unverified_copy INTEGER")
            await db.execute(
                "UPDATE script_versions SET unverified_copy=0 WHERE project_id IN ("
                "SELECT id FROM projects WHERE derived_from_project_id IS NULL"
                " AND branched_from_version_id IS NULL)"
            )
        if "export_scale" not in cols:
            # NULL on every earlier row: no release before this one recorded the
            # scale a build was exported at.
            await db.execute("ALTER TABLE script_versions ADD COLUMN export_scale REAL")
        if "from_tree" not in cols:
            # NULL, read as not, on every earlier row: no release before this one
            # wrote a version from a change to its tree.
            await db.execute("ALTER TABLE script_versions ADD COLUMN from_tree INTEGER")
        if "steps_json" not in cols:
            # NULL, read as none, on every earlier row: the assembly steps of a
            # version's tree, kept beside it rather than in its nodes, so they
            # key nothing.
            await db.execute("ALTER TABLE script_versions ADD COLUMN steps_json TEXT")
        node_rows = await (await db.execute("PRAGMA table_info(nodes)")).fetchall()
        if node_rows and "used_at" not in {r["name"] for r in node_rows}:
            # When a node was last stored, found or read, which the collection
            # of nodes no one holds goes by. A node stored before it was
            # recorded was last used when it was made, as far as anyone knows.
            await db.execute("ALTER TABLE nodes ADD COLUMN used_at TEXT")
            await db.execute("UPDATE nodes SET used_at = created_at")
        msg_rows = await (await db.execute("PRAGMA table_info(chat_messages)")).fetchall()
        msg_cols = {r["name"] for r in msg_rows}
        if msg_cols and "blocks_json" not in msg_cols:
            # Legacy chat_messages rows back-fill to NULL (an empty block list).
            await db.execute("ALTER TABLE chat_messages ADD COLUMN blocks_json TEXT")
        art_rows = await (await db.execute("PRAGMA table_info(artifacts)")).fetchall()
        art_cols = {r["name"] for r in art_rows}
        if art_cols and "part" not in art_cols:
            # Which file of its kind an artifact is. A version used to hold one
            # file per kind by convention, with nothing enforcing it: a second
            # row of a kind inserted fine and then hid the first, because the
            # single-artifact read took one row and there was no second axis to
            # tell them apart.
            #
            # NOT NULL with a default is the one shape ALTER TABLE accepts, and
            # the shape is load-bearing rather than tidy: SQLite counts NULLs as
            # distinct in a unique index, so a nullable column would leave the
            # index below unable to see a duplicate — on exactly the databases
            # this migration exists to rescue. It also leaves a migrated schema
            # identical to a fresh one, so the two cannot drift into answering
            # differently.
            await db.execute("ALTER TABLE artifacts ADD COLUMN part INTEGER NOT NULL DEFAULT 0")
            # Every existing row arrives at 0, so a version that already held two
            # files of one kind now holds two zeroes. Number them by the order
            # they were written, which is the only order there is, before the
            # index below would refuse them. Inside the branch because this is a
            # one-time repair: afterwards `add_artifact` is the only writer, and
            # it assigns the ordinal itself.
            await db.execute(
                "UPDATE artifacts SET part = ("
                " SELECT COUNT(*) FROM artifacts prior"
                " WHERE prior.version_id = artifacts.version_id"
                " AND prior.kind = artifacts.kind AND prior.id < artifacts.id"
                ")"
            )
        # The guard the table never had. It is created after the renumbering
        # above and not in _SCHEMA, because nothing ever stopped two rows of one
        # kind being written: creating it first would raise during init() on
        # exactly the databases the renumbering exists to rescue.
        await db.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_artifacts_version_kind_part "
            "ON artifacts(version_id, kind, part)"
        )
        # Seed a chat session for every project that lacks one (1:1 invariant). Idempotent:
        # the LEFT JOIN filter skips projects that already have a session, so a second
        # init() is a no-op. No message rows are synthesized for legacy versions here.
        ts = _now()
        await db.execute(
            "INSERT INTO chat_sessions(project_id, created_at, updated_at) "
            "SELECT p.id, ?, ? FROM projects p "
            "LEFT JOIN chat_sessions s ON s.project_id = p.id "
            "WHERE s.id IS NULL",
            (ts, ts),
        )

    def _connect(self) -> aiosqlite.Connection:
        conn = aiosqlite.connect(self.db_path)
        return _ConfiguredConnection(conn)

    def version_artifact_dir(self, version_id: int) -> str:
        d = self.artifacts_dir / str(version_id)
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    # ---- projects -------------------------------------------------------
    async def create_project(
        self, name: str, *, catalog_item_id: str | None = None, owner: Owner = UNSCOPED
    ) -> Project:
        """Create a project. ``catalog_item_id`` marks it as that catalog item.

        The catalog loader passes it so a loaded item is read-only from the
        moment its row exists — there is no window where it is on disk as an
        ordinary project. Everything else leaves it NULL and stays editable.

        ``owner`` is written in the same transaction for the same reason: there
        must be no moment at which a row exists belonging to nobody, because a
        row belonging to nobody is a row the visibility rule hides from
        everybody. It defaults to the single user of an unhosted build, which is
        what every caller wants until a build starts hosting more than one
        person; ``SYSTEM_KEY`` is what the bundled catalogue is loaded under.
        """
        ts = _now()
        mine = acting_owner(owner)
        async with self._connect() as db:
            cur = await db.execute(
                "INSERT INTO projects(name, created_at, updated_at, catalog_item_id, owner) "
                "VALUES (?,?,?,?,?)",
                (name, ts, ts, catalog_item_id, mine),
            )
            project_id = cur.lastrowid
            await db.execute(
                "INSERT INTO chat_sessions(project_id, created_at, updated_at) VALUES (?,?,?)",
                (project_id, ts, ts),
            )
            await db.commit()
            return Project(
                project_id, name, ts, ts, None, catalog_item_id=catalog_item_id, owner=mine
            )

    async def project_id_for_catalog_item(
        self, item_id: str, *, owner: Owner = UNSCOPED, own: bool = False
    ) -> int | None:
        """The project this catalog item was loaded as, or ``None`` if it is not.

        This is what makes loading idempotent. Asking the db rather than the
        ledger means a ledger nobody can read cannot make an already-loaded item
        look absent — which would import the whole catalog a second time and
        leave the first copy behind as an editable orphan.

        Scoped, and it has to be: unscoped, the second person to import an item
        would be told it was already held and handed the first person's project.

        A principal can hold an item of an id the build holds too; its own copy
        is the answer, as it is the one its received catalogue loads. ``own``
        asks for that copy alone, which is what loading one holder's catalogue
        asks: the build's copy is not that holder's to replace or clear.
        """
        pred, params = _owner_sql(owner, write=own)
        mine_first, first = ("", ()) if owner is UNSCOPED else ("owner != ?, ", (owner,))
        async with self._connect() as db:
            row = await (
                await db.execute(
                    f"SELECT id FROM projects WHERE catalog_item_id=? AND {pred} "
                    f"ORDER BY {mine_first}id LIMIT 1",
                    (item_id, *params, *first),
                )
            ).fetchone()
        return row["id"] if row else None

    async def catalog_item_ids(
        self, *, owner: Owner = UNSCOPED, own: bool = False
    ) -> dict[int, str]:
        """``project_id -> catalog item id`` for every catalog project ``owner``
        reads, or with ``own`` for every one it owns.

        One query for a whole response: the project list needs to mark each row
        and would otherwise ask per project.
        """
        pred, params = _owner_sql(owner, write=own)
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT id, catalog_item_id FROM projects "
                    f"WHERE catalog_item_id IS NOT NULL AND {pred}",
                    params,
                )
            ).fetchall()
        return {r["id"]: r["catalog_item_id"] for r in rows}

    async def take_earlier_load(
        self, name: str, steps: Sequence[tuple[str, str, str]], item_id: str
    ) -> EarlierLoads:
        """Mark as catalogue item ``item_id`` the one project named ``name`` shaped
        exactly as the loader writes ``steps``, and return every project so shaped,
        with the local person's other unmarked projects of that name, passed over.

        ``steps`` is each step's instruction with the user's and the assistant's words
        the loader replays beside it. A project is so shaped where it is unmarked,
        neither cloned nor branched from another project, the local person's (the owner
        column's migration gave every unmarked row to them), with no record a plugin
        keeps against it, one version to each step whose prompt is that step's
        instruction, the last current, and a chat that is the replay word for word. A
        new version, a chat turn, a revert or a plugin's record breaks the shape: each
        says somebody did something with the project, and a plugin's says it whatever
        the chat says, which is the one thing a person's words could be made to match.
        Artifacts are not compared. Where more than one is so shaped, none is marked.
        The look and the mark are one transaction, so nothing written between them is
        marked with it.

        Marking files the project under the build, as :meth:`set_catalog_item_id`
        does, and is unscoped and absent from the request-facing view for the
        reason that is.
        """
        if not steps:
            return EarlierLoads([], [])
        replay = [
            message
            for _, user, assistant in steps
            for message in (("user", user), ("assistant", assistant))
        ]
        found: list[int] = []
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            projects = await (
                await db.execute(
                    "SELECT id, current_version_id FROM projects WHERE name = ? "
                    "AND catalog_item_id IS NULL AND derived_from_project_id IS NULL "
                    "AND branched_from_version_id IS NULL AND owner = ? "
                    "AND NOT EXISTS (SELECT 1 FROM project_plugin_data d "
                    "WHERE d.project_id = projects.id) ORDER BY id",
                    (name, LOCAL.key),
                )
            ).fetchall()
            for project in projects:
                versions = await (
                    await db.execute(
                        "SELECT id, prompt FROM script_versions WHERE project_id = ? ORDER BY id",
                        (project["id"],),
                    )
                ).fetchall()
                messages = await (
                    await db.execute(
                        "SELECT m.role, m.content FROM chat_messages m "
                        "JOIN chat_sessions s ON s.id = m.session_id "
                        "WHERE s.project_id = ? ORDER BY m.seq, m.id",
                        (project["id"],),
                    )
                ).fetchall()
                if (
                    [version["prompt"] for version in versions] == [step[0] for step in steps]
                    and project["current_version_id"] == versions[-1]["id"]
                    and [(m["role"], m["content"]) for m in messages] == replay
                ):
                    found.append(project["id"])
            named = await (
                await db.execute(
                    "SELECT id FROM projects WHERE name = ? AND catalog_item_id IS NULL "
                    "AND owner = ? ORDER BY id",
                    (name, LOCAL.key),
                )
            ).fetchall()
            if len(found) == 1:
                await db.execute(
                    "UPDATE projects SET catalog_item_id=?, owner=? WHERE id=?",
                    (item_id, SYSTEM_KEY, found[0]),
                )
            await db.commit()
        return EarlierLoads(found, [row["id"] for row in named if row["id"] not in found])

    async def set_catalog_item_id(
        self, project_id: int, item_id: str | None, *, owner: str = SYSTEM_KEY
    ) -> None:
        """Point an existing project row at a catalog item (or clear it).

        The legacy ledger back-fill needs this, and so does a load setting a
        loaded copy aside for its replacement; loading sets the column at
        insert. Marking a row as a catalogue item also files it under ``owner``,
        the holder whose catalogue the item is in: the build for the shared
        catalogue, which is all a legacy database holds. Leaving the owner alone
        would let a legacy database end up holding catalogue items belonging to
        one person, which the loader would not recognise as loaded and would
        import a second time beside them.

        Unscoped, and deliberately absent from the request-facing view: it is a
        migration helper, and a route that could call it could hand its own
        project to every principal by declaring it a catalogue item.
        """
        async with self._connect() as db:
            if item_id is None:
                await db.execute(
                    "UPDATE projects SET catalog_item_id=NULL WHERE id=?", (project_id,)
                )
            else:
                await db.execute(
                    "UPDATE projects SET catalog_item_id=?, owner=? WHERE id=?",
                    (item_id, owner, project_id),
                )
            await db.commit()

    async def set_catalog_geometry(
        self,
        project_id: int,
        geometry: Sequence[tuple[float | None, Sequence[float] | None]],
    ) -> None:
        """Set each version's recorded volume and size on a catalogue project, one
        ``(volume, bbox)`` per version in the order they were filed.

        For an item filed before its sizes were converted to millimetres. Writing
        them where they are keeps the project, and with it every copy that names
        the project as its source, where loading the item again would replace it.
        Setting values rather than scaling the ones there makes it safe to repeat.

        Raises ``ValueError`` unless the project is a catalogue item with one
        version for each entry. Unscoped, and absent from the request-facing
        view, as ``set_catalog_item_id`` is: the rows it writes belong to the build.
        """
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT v.id FROM script_versions v JOIN projects p ON p.id = v.project_id "
                    "WHERE v.project_id=? AND p.catalog_item_id IS NOT NULL ORDER BY v.id",
                    (project_id,),
                )
            ).fetchall()
            if len(rows) != len(geometry):
                raise ValueError(
                    f"project {project_id} has {len(rows)} catalogue versions, "
                    f"not the {len(geometry)} given"
                )
            for (version_id,), (volume, bbox) in zip(rows, geometry, strict=True):
                await db.execute(
                    "UPDATE script_versions SET volume=?, bbox_json=? WHERE id=?",
                    (volume, json.dumps(list(bbox)) if bbox else None, version_id),
                )
            await db.commit()

    async def list_projects(self, *, owner: Owner = UNSCOPED) -> list[Project]:
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            rows = await (
                await db.execute(f"SELECT * FROM projects WHERE {pred} ORDER BY id", params)
            ).fetchall()
        return [_project(r) for r in rows]

    async def get_project(self, project_id: int, *, owner: Owner = UNSCOPED) -> Project | None:
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    f"SELECT * FROM projects WHERE id=? AND {pred}", (project_id, *params)
                )
            ).fetchone()
        return _project(row) if row else None

    async def rename_project(
        self, project_id: int, name: str, *, owner: Owner = UNSCOPED
    ) -> Project | None:
        """Rename a project, or ``None`` when this owner has no such project.

        Somebody else's project answers ``None`` rather than a refusal, which is
        the same answer a project that does not exist gives. That is deliberate:
        telling the two apart would confirm the row is there.
        """
        pred, params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            cur = await db.execute(
                f"UPDATE projects SET name=?, updated_at=? WHERE id=? AND {pred}",
                (name, _now(), project_id, *params),
            )
            await db.commit()
            if cur.rowcount == 0:
                return None
        return await self.get_project(project_id, owner=owner)

    async def record_plugin_data(
        self, project_id: int, plugin: str, data: Mapping[str, Any], *, owner: Owner = UNSCOPED
    ) -> bool:
        """Keep one build's own record against a project, or say there is no such project.

        The place a build installed beside this one puts what it needs to
        remember about a project — where it published it, what was chosen at the
        time — without the schema naming that build or this engine reading what
        it wrote. Keyed by the build, so two of them cannot overwrite each
        other's half of a shared blob.

        Replaces rather than merges, on the same rule the publish record it
        replaced followed: the record describes the last thing that happened,
        and a value carried over from an earlier one it was not part of would be
        a claim nobody made this time. The caller assembles the whole record.

        The foreign key is what removes it: deleting a project takes its plugin
        records with it, so a build that is uninstalled and reinstalled does not
        find rows pointing at projects that are gone.

        One statement, and that is the point rather than brevity. Asking whether
        the project exists and then writing would be two, with nothing holding
        the answer still between them — a project deleted in the gap turns a
        foreign key into an exception, and the caller most likely to be here is
        recording a publish that has *already happened*. Reporting that as a
        failure sends the next attempt into a duplicate. `WHERE EXISTS` makes
        the check and the write the same operation, so the honest answers are
        "written" and "there is no such project" and there is no third one.
        """
        pred, owner_params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            cur = await db.execute(
                "INSERT INTO project_plugin_data(project_id, plugin, data_json, updated_at)"
                f" SELECT ?,?,?,? WHERE EXISTS (SELECT 1 FROM projects WHERE id=? AND {pred})"
                " ON CONFLICT(project_id, plugin) DO UPDATE SET"
                " data_json=excluded.data_json, updated_at=excluded.updated_at",
                (project_id, plugin, json.dumps(dict(data)), _now(), project_id, *owner_params),
            )
            await db.commit()
        return cur.rowcount > 0

    async def plugin_data_for(
        self, project_ids: Sequence[int], plugin: str, *, owner: Owner = UNSCOPED
    ) -> dict[int, dict]:
        """The same, for many projects at once, keyed by project id.

        A listing asks this about every project it shows, and each `plugin_data`
        opens its own connection — so the per-row version turns one page into as
        many connections as the user has projects. Absent records are absent
        from the answer rather than present as ``None``, so a caller still tells
        "never written" from "written empty" by asking whether the key is there.

        The ids arrive from the caller, so ownership is decided here by joining
        rather than by trusting the list: a caller that assembled it from its own
        listing passes only its own, and one that did not gets nothing back for
        the rest.
        """
        found: dict[int, dict] = {}
        ids = list(project_ids)
        if not ids:
            return found
        pred, owner_params = _owner_sql(owner)
        async with self._connect() as db:
            for start in range(0, len(ids), _SQL_IN_CHUNK):
                chunk = ids[start : start + _SQL_IN_CHUNK]
                placeholders = ",".join("?" * len(chunk))
                rows = await (
                    await db.execute(
                        "SELECT d.project_id, d.data_json FROM project_plugin_data d"
                        " JOIN projects ON projects.id = d.project_id"
                        f" WHERE d.plugin=? AND d.project_id IN ({placeholders}) AND {pred}",
                        (plugin, *chunk, *owner_params),
                    )
                ).fetchall()
                for row in rows:
                    record = _plugin_record(row["data_json"])
                    if record is not None:
                        found[row["project_id"]] = record
        return found

    async def plugin_data(
        self, project_id: int, plugin: str, *, owner: Owner = UNSCOPED
    ) -> dict | None:
        """What that build last recorded against this project, or nothing.

        Nothing rather than an empty record: "never written" and "written empty"
        are different answers, and a build deciding whether this is the first
        publish needs to tell them apart. Somebody else's project is a third
        case that answers the same as the first, on purpose.
        """
        pred, owner_params = _owner_sql(owner)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT d.data_json FROM project_plugin_data d"
                    " JOIN projects ON projects.id = d.project_id"
                    f" WHERE d.project_id=? AND d.plugin=? AND {pred}",
                    (project_id, plugin, *owner_params),
                )
            ).fetchone()
        if row is None:
            return None
        return _plugin_record(row["data_json"])

    async def delete_project(
        self,
        project_id: int,
        *,
        released: Callable[[list[str]], object] | None = None,
        owner: Owner = UNSCOPED,
    ) -> bool:
        """Delete a project and its artifact blobs; ``False`` if this owner has none.

        The version ids are collected under the same scope as the delete, so a
        refused delete cannot take anybody's files with it — the list is empty
        for a project this owner cannot see, and the ``DELETE`` matches nothing.

        Its versions let go of the nodes they held in the delete's own
        transaction, under the same scope, so no node is held for a version that
        is gone. Once that is committed, ``released`` is handed the keys of those
        nodes, for whoever retires one nothing holds any longer: the rows are
        this store's, but a node's files are the solid store's.
        """
        pred, owner_params = _owner_sql(owner, write=True)
        version_ids = [v.id for v in await self.list_versions(project_id, owner=owner)]
        holders = (
            "SELECT ? || script_versions.id FROM script_versions JOIN projects ON projects.id ="
            f" script_versions.project_id WHERE projects.id = ? AND {pred}"
        )
        held = (_VERSION_HOLDER, project_id, *owner_params)
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            keys = [
                r["key"]
                for r in await (
                    await db.execute(
                        f"SELECT DISTINCT key FROM node_owners WHERE owner IN ({holders})"
                        " ORDER BY key",
                        held,
                    )
                ).fetchall()
            ]
            await db.execute(f"DELETE FROM node_owners WHERE owner IN ({holders})", held)
            cur = await db.execute(
                f"DELETE FROM projects WHERE id=? AND {pred}", (project_id, *owner_params)
            )
            await db.commit()
            deleted = cur.rowcount > 0
        if not deleted:
            return False
        for vid in version_ids:  # remove blob dirs too
            shutil.rmtree(self.artifacts_dir / str(vid), ignore_errors=True)
        if keys and released is not None:
            released(keys)
        return True

    async def branch_project(
        self,
        version_id: int,
        *,
        name: str | None = None,
        owner: Owner = UNSCOPED,
    ) -> Project | None:
        """Fork ``version_id`` into a brand-new project (an alternative line).

        Reuses ``create_project`` + ``add_version`` + ``set_current_version``: the
        new project is seeded with a single version copying the source version's
        code/params (its starting and current model), and ``branched_from_version_id``
        records the origin. A source with a ``root_key`` gives the seed its root and
        holds, as a clone does. The source project is left untouched. Returns ``None``
        when the source version does not exist.

        The branch belongs to whoever asked for it, not to whoever owns the
        source. Branching the bundled catalogue is exactly the case: the source
        is the build's and read-only, and the point of the operation is to come
        away with something of your own that you can change.
        """
        source = await self.get_version(version_id, owner=owner)
        if source is None:
            return None
        mine = acting_owner(owner)
        origin = await self.get_project(source.project_id, owner=owner)
        branch_name = name or (f"{origin.name} (branch)" if origin else "Branch")
        project = await self.create_project(branch_name, owner=mine)
        # The origin goes in before the seed. Writes that stop between the two then
        # leave a branch that knows where it came from and has no model yet, rather
        # than a model that reads as one nothing was branched from.
        async with self._connect() as db:
            await db.execute(
                "UPDATE projects SET branched_from_version_id=?, updated_at=? WHERE id=?",
                (version_id, _now(), project.id),
            )
            await db.commit()
        seed = await self.add_version(
            project.id,
            source.prompt,
            source.code,
            source.ok,
            source.error,
            source.volume,
            source.bbox,
            parameters=dict(source.parameters),
            built_as_assembly=source.built_as_assembly,
            parts=source.parts,
            owner=mine,
            unverified_copy=source.unverified_copy is not False,
            export_scale=source.export_scale,
            from_tree=source.from_tree,
        )
        if source.root_key is not None:
            # Its tree too, so a seed a node edit wrote can still be changed and
            # rebuilt through it: its script does not hold that edit.
            await self._hold_as_clone(source.id, seed.id)
        await self.set_current_version(project.id, seed.id, owner=mine)
        return await self.get_project(project.id, owner=mine)

    async def clone_project(
        self,
        project_id: int,
        *,
        name: str | None = None,
        owner: Owner = UNSCOPED,
    ) -> Project | None:
        """Deep-copy a whole project into a new one: every main-line version
        (prompt + code + geometry + artifact files), the chat history, and the
        current-version pointer. The copy of a version with a ``root_key``
        records the same root and holds the nodes that version holds, so they
        stay while either is kept; the files a version registers are copied.
        Unlike :meth:`branch_project` (which seeds a single version), this
        reproduces the full conversation and code ladder so the copy opens fully
        populated and editable. Forge candidate rows (losers) are not copied.
        Returns ``None`` if the source project is missing.

        Raises :class:`PieceMissing` when one of several numbered files of a kind
        is missing, and leaves nothing behind: a file missing from the start is
        found before anything is written, and a copy that fails once it has begun
        is deleted. A missing file of a kind held in one is left out of the copy.

        Customize-from-catalog (#22) rides on exactly this deep copy:

        * **Context seeding is replayed history, not system-prompt injection.**
          The catalog loader already persisted each step's re-authored transcript
          (user_prompt / assistant_message) as ordinary chat messages, and this
          method copies them verbatim. ``POST /chat`` then assembles the clone's
          first-turn model context from that replayed history plus a leading
          current-model block — see
          ``backend.routers.chat._replay_history`` / ``_current_model`` and
          ``cadless.agent._model_context_block``. So the first message on a
          clone can immediately be a modification ("make the bore 10 mm") with
          the whole baseline build conversation in context. No LLM/Bedrock call
          happens here: cloning is pure store + file copying.
        * **Provenance**: ``derived_from_project_id`` records the source project
          so the API/UI can resolve "based on <catalog item>" and link back.

        The copy belongs to whoever asked for it, which is what makes
        customize-from-catalog work at all: the source is the build's read-only
        catalogue row and the copy has to be the person's own and editable.
        Everything read out of the source is read under the caller's scope, so a
        project they cannot see is one they cannot copy either.
        """
        source = await self.get_project(project_id, owner=owner)
        if source is None:
            return None
        # Forge losers are not copied; only the main line is.
        versions = [
            v
            for v in await self.list_versions(project_id, owner=owner)
            if v.candidate_of_version_id is None
        ]
        artifacts = {v.id: await self.list_artifacts(v.id, owner=owner) for v in versions}
        # Every numbered file is looked for before anything is written: nothing
        # below is one transaction. A missing file of a kind held in one is left
        # out, which renumbers nothing.
        for found in artifacts.values():
            pieces = _held_in_pieces(found)
            for a in found:
                if a.kind in pieces and not Path(a.path).exists():
                    raise PieceMissing(a.kind, a.part, pieces[a.kind])
        mine = acting_owner(owner)
        clone = await self.create_project(name or f"{source.name} (copy)", owner=mine)
        try:
            async with self._connect() as db:
                await db.execute(
                    "UPDATE projects SET derived_from_project_id=? WHERE id=?",
                    (project_id, clone.id),
                )
                await db.commit()
            id_map: dict[int, int] = {}
            for v in versions:
                new_v = await self.add_version(
                    clone.id,
                    v.prompt,
                    v.code,
                    v.ok,
                    v.error,
                    v.volume,
                    v.bbox,
                    parameters=dict(v.parameters),
                    parent_version_id=id_map.get(v.parent_version_id),
                    plan_step=v.plan_step,
                    built_as_assembly=v.built_as_assembly,
                    parts=v.parts,
                    owner=mine,
                    created_at=v.created_at,
                    unverified_copy=v.unverified_copy is not False,
                    export_scale=v.export_scale,
                    from_tree=v.from_tree,
                )
                id_map[v.id] = new_v.id
                if v.root_key is not None:
                    await self._hold_as_clone(v.id, new_v.id)
                pieces = _held_in_pieces(artifacts[v.id])
                for a in artifacts[v.id]:
                    src = Path(a.path)
                    if not src.exists() and a.kind in pieces:
                        # Gone since it was looked for: stopped, rather than
                        # going on to file the later ones one number down.
                        raise PieceMissing(a.kind, a.part, pieces[a.kind])
                    if src.exists():
                        # Copied by basename: a version's files share one folder,
                        # where no two can share a name, so the pieces of a kind
                        # land apart. Files kept in subfolders would need a
                        # part-aware destination here.
                        # Made new in the version's directory, held, so a link
                        # already at the name is refused rather than written
                        # through.
                        directory = self.version_artifact_dir(new_v.id)
                        with held_dir(directory) as held:
                            copy_new(src, held, src.name)
                        dst = Path(directory) / src.name
                        await self.add_artifact(new_v.id, a.kind, str(dst), owner=mine)
            src_session = await self.get_or_create_session(project_id, owner=owner)
            new_session = await self.get_or_create_session(clone.id, owner=mine)
            for m in await self.list_messages(src_session.id, owner=owner):
                await self.add_message(
                    new_session.id,
                    m.role,
                    m.content,
                    status=m.status,
                    error=m.error,
                    version_id=id_map.get(m.version_id) if m.version_id else None,
                    blocks=m.blocks,
                    owner=mine,
                    created_at=m.created_at,
                )
            if source.current_version_id is not None and source.current_version_id in id_map:
                await self.set_current_version(
                    clone.id, id_map[source.current_version_id], owner=mine
                )
        except Exception:
            # Half a copy is no copy: what was made so far goes, and the
            # failure is the caller's to see.
            await self.delete_project(clone.id, owner=mine)
            raise
        return await self.get_project(clone.id, owner=mine)

    async def _hold_as_clone(self, source_id: int, version_id: int) -> None:
        """Give ``version_id``, a copy of the version ``source_id``, that version's root and holds.

        The copy records the root the source version records and holds, as
        ``version:<version_id>``, every node the source version holds, so the
        nodes stay while either version is kept. All in one write transaction,
        which reads the root from the source's row and finds the source still
        holding it, and finds the copy still there before holding anything: a
        source that let go of its root, or whose root was retired, leaves the
        copy without one, as a version whose solid was not kept, and a copy
        deleted meanwhile is left no holds that nothing would let go of.
        """
        source = f"{_VERSION_HOLDER}{source_id}"
        async with self._connect() as db:
            # IMMEDIATE, not deferred: the read below then runs inside the write
            # lock, so a source delete cannot commit between it and the writes,
            # which would leave the copy a root and no holds.
            await db.execute("BEGIN IMMEDIATE")
            row = await (
                await db.execute(
                    "SELECT v.root_key FROM script_versions v JOIN node_owners o"
                    " ON o.key = v.root_key AND o.owner = ? WHERE v.id = ?",
                    (source, source_id),
                )
            ).fetchone()
            if row is None:
                return
            # The steps with it: they are the tree's, kept beside it.
            cur = await db.execute(
                "UPDATE script_versions SET root_key = ?,"
                " steps_json = (SELECT steps_json FROM script_versions WHERE id = ?)"
                " WHERE id = ?",
                (row[0], source_id, version_id),
            )
            if cur.rowcount == 0:
                return
            await db.execute(
                "INSERT OR IGNORE INTO node_owners (key, owner)"
                " SELECT key, ? FROM node_owners WHERE owner = ?",
                (f"{_VERSION_HOLDER}{version_id}", source),
            )
            await db.commit()

    # ---- versions -------------------------------------------------------
    async def add_version(
        self,
        project_id: int,
        prompt: str,
        code: str | None,
        ok: bool,
        error: str | None = None,
        volume: float | None = None,
        bbox: tuple[float, float, float] | None = None,
        parameters: dict | None = None,
        parent_version_id: int | None = None,
        candidate_of_version_id: int | None = None,
        plan_step: int | None = None,
        built_as_assembly: bool = False,
        parts: list[dict] | None = None,
        *,
        owner: Owner = UNSCOPED,
        created_at: str | None = None,
        unverified_copy: bool = False,
        export_scale: float | None = None,
        from_tree: bool = False,
        tree: Rekeyed | None = None,
    ) -> ScriptVersion:
        """Append a version to a project.

        ``created_at`` is now unless given: a copy gives the time the version it
        copies was built, so the copy's versions and messages keep their order.
        ``unverified_copy`` is given by a copy of a version that holds one, so a
        copy passes the mark on rather than clearing it.
        ``export_scale`` is the scale the version's files were exported at.
        ``from_tree`` marks a version a change to its tree wrote, whose code
        does not hold that change. ``tree`` is the tree of nodes the version is:
        its members nodes and the rows placing their members are written, every
        node of it held for the version as ``version:<id>``, and its key made
        the version's ``root_key``, in the transaction that writes the version,
        so a version is never written without the tree it was built as.

        The version returned holds ``parameters`` as they were recorded, keys as
        text and tuples as lists, so it reads as the version read back does.

        Raises :class:`LookupError` when this owner has no such project, rather
        than writing into somebody else's, and where a leaf or kept node of
        ``tree`` is gone; nothing is written then. It is a raise and not a ``None``
        because every caller here has already found the project — a miss means
        the project went away underneath, or that a caller reached past its own
        scope, and both are worth stopping for rather than absorbing.
        """
        ts = created_at or _now()
        bbox_json = json.dumps(list(bbox)) if bbox else None
        params = parameters or {}
        params_json = json.dumps(params) if params else None
        # Kept only in the shape a reader can take, and within its bounds: the
        # list comes from a worker, and a row that fails to read fails every
        # read of the project's versions. Refused out loud: its parts are then
        # named by number, and nothing else says why.
        record = parts_record(parts)
        if parts is not None and record is None:
            logger.warning("a version's part list was refused; its parts are named by number")
        parts = record
        pred, owner_params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            cur = await db.execute(
                "INSERT INTO script_versions"
                "(project_id,prompt,code,ok,error,volume,bbox_json,parameters_json,"
                "parent_version_id,candidate_of_version_id,plan_step,built_as_assembly,"
                "parts_json,created_at,unverified_copy,export_scale,from_tree)"
                " SELECT ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?"
                f" WHERE EXISTS (SELECT 1 FROM projects WHERE id=? AND {pred})",
                (
                    project_id,
                    prompt,
                    code,
                    int(ok),
                    error,
                    volume,
                    bbox_json,
                    params_json,
                    parent_version_id,
                    candidate_of_version_id,
                    plan_step,
                    int(built_as_assembly),
                    json.dumps(parts) if parts is not None else None,
                    ts,
                    int(unverified_copy),
                    export_scale,
                    int(from_tree),
                    project_id,
                    *owner_params,
                ),
            )
            if cur.rowcount == 0:
                raise LookupError(f"no project {project_id} for this owner")
            if tree is not None:
                await _record_tree(db, cur.lastrowid, tree)
            await db.execute("UPDATE projects SET updated_at=? WHERE id=?", (ts, project_id))
            await db.commit()
            return ScriptVersion(
                cur.lastrowid,
                project_id,
                prompt,
                code,
                ok,
                error,
                volume,
                bbox,
                ts,
                json.loads(params_json) if params_json else {},
                parent_version_id,
                candidate_of_version_id,
                plan_step,
                built_as_assembly,
                parts,
                None if tree is None else tree.key,
                unverified_copy=unverified_copy,
                export_scale=export_scale,
                from_tree=from_tree,
            )

    async def settle_copies(self, previews: Callable[[list[str]], Iterable[str]]) -> int:
        """Settle every version an earlier release wrote before copies were marked.

        ``previews`` answers which of the catalog ids it is given may be shown
        only as an unverified preview; it is called once, off the event loop,
        with every id a lineage reaches. Returns how many versions were marked.

        A version is marked when the copy or the branch made it and its project's
        lineage reaches an item that is a preview, or cannot be followed to its
        end. A copy made it when it is older than the project, which a copy keeps
        the times of; a copy that kept none made every version it holds. A
        branch made its first version, its seed. A version built in the project
        since is the engine's own.

        A lineage that breaks -- a row it names is gone, or it comes back on
        itself -- is marked rather than let through: nothing is left to say the
        original was not a preview, and a rerun ends the mark. Settled once, so
        a row removed after this cannot turn a settled copy unverified.
        """
        async with self._connect() as db:
            unsettled = await (
                await db.execute(
                    "SELECT id, project_id, created_at FROM script_versions"
                    " WHERE unverified_copy IS NULL ORDER BY id"
                )
            ).fetchall()
            if not unsettled:
                return 0
            projects = {
                r["id"]: r
                for r in await (
                    await db.execute(
                        "SELECT id, created_at, derived_from_project_id,"
                        " branched_from_version_id, catalog_item_id FROM projects"
                    )
                ).fetchall()
            }
            seeds: dict[int, int] = {}
            version_project: dict[int, int] = {}
            for r in await (
                await db.execute("SELECT id, project_id FROM script_versions ORDER BY id")
            ).fetchall():
                version_project[r["id"]] = r["project_id"]
                seeds.setdefault(r["project_id"], r["id"])
        known: dict[int, Any] = {}
        roots = {
            project_id: _lineage_root(project_id, projects, version_project, known)
            for project_id in {r["project_id"] for r in unsettled}
        }
        items = sorted({root for root in roots.values() if isinstance(root, str)})
        bad_items = set(await asyncio.to_thread(previews, items)) if items else set()
        made = _made_by_copying(unsettled, projects, seeds)
        marked = {
            r["id"]
            for r in unsettled
            if r["id"] in made
            and (roots[r["project_id"]] is _BROKEN or roots[r["project_id"]] in bad_items)
        }
        settle = (
            "UPDATE script_versions SET unverified_copy=? WHERE id=? AND unverified_copy IS NULL"
        )
        async with self._connect() as db:
            # Counted from what was written: a version another process settled
            # meanwhile keeps its answer and is not counted here.
            cursor = await db.executemany(settle, [(1, vid) for vid in sorted(marked)])
            written = cursor.rowcount
            await db.executemany(settle, [(0, r["id"]) for r in unsettled if r["id"] not in marked])
            await db.commit()
        return max(written, 0)

    async def mark_rebuilt(
        self,
        version_id: int,
        *,
        volume: float | None,
        bbox: Sequence[float] | None,
        files: Mapping[str, str],
        owner: Owner = UNSCOPED,
    ) -> None:
        """Make ``version_id`` this engine's own once its files were rebuilt.

        The rebuild wrote ``files``, one path per kind, and measured ``volume``
        and ``bbox``. Those paths become the version's only rows: every other
        file it holds was copied with it and is let go, a row of a rebuilt kind
        included where it names another file, since that file is the package's
        whatever its kind. The mark is cleared in the same transaction. Raises
        :class:`LookupError` when this owner has no such version.
        """
        sizes = {kind: Path(path).stat().st_size for kind, path in files.items()}
        # As files, not spellings: a row stored while the data directory was
        # named relative to where the server ran names a rebuilt file another
        # way, and read as another file it would be deleted.
        written = {_file_key(path) for path in files.values()}
        pred, owner_params = _owner_sql(owner, write=True)
        mine = f"SELECT id FROM projects WHERE {pred}"
        async with self._connect() as db:
            cur = await db.execute(
                "UPDATE script_versions SET volume=?, bbox_json=?, unverified_copy=0"
                f" WHERE id=? AND project_id IN ({mine})",
                (
                    volume,
                    json.dumps(list(bbox)) if bbox else None,
                    version_id,
                    *owner_params,
                ),
            )
            if cur.rowcount == 0:
                raise LookupError(f"no version {version_id} for this owner")
            stale = await (
                await db.execute(
                    "SELECT id, path, kind FROM artifacts WHERE version_id=?", (version_id,)
                )
            ).fetchall()
            gone = [r for r in stale if files.get(r["kind"]) != r["path"]]
            await db.executemany("DELETE FROM artifacts WHERE id=?", [(r["id"],) for r in gone])
            kept = {(r["kind"], r["path"]) for r in stale if r not in gone}
            # A kept row names a file the rebuild just wrote over, so its size is
            # the new file's, not the package's.
            await db.executemany(
                "UPDATE artifacts SET bytes=? WHERE id=?",
                [(sizes[r["kind"]], r["id"]) for r in stale if r not in gone],
            )
            await db.executemany(
                "INSERT INTO artifacts(version_id,kind,path,bytes,part) VALUES (?,?,?,?,0)",
                [
                    (version_id, kind, path, sizes[kind])
                    for kind, path in files.items()
                    if (kind, path) not in kept
                ],
            )
            await db.commit()
        for r in gone:
            if _file_key(r["path"]) not in written:
                with contextlib.suppress(FileNotFoundError):
                    Path(r["path"]).unlink()

    async def refile_sizes(
        self,
        version_id: int,
        *,
        volume: float | None,
        bbox: Sequence[float] | None,
        owner: Owner = UNSCOPED,
    ) -> None:
        """File ``version_id``'s volume and size, in millimetres, as a rebuild of it
        just measured them. Raises :class:`LookupError` when this owner has no such
        version."""
        pred, owner_params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            cur = await db.execute(
                "UPDATE script_versions SET volume=?, bbox_json=?"
                f" WHERE id=? AND project_id IN (SELECT id FROM projects WHERE {pred})",
                (volume, json.dumps(list(bbox)) if bbox else None, version_id, *owner_params),
            )
            if cur.rowcount == 0:
                raise LookupError(f"no version {version_id} for this owner")
            await db.commit()

    async def set_version_scale(
        self, version_id: int, scale: float, *, owner: Owner = UNSCOPED
    ) -> bool:
        """Record ``scale`` as the one ``version_id``'s script is built at, where none
        is recorded yet: ``False`` where one already was, or this owner has no such
        version. A recorded scale is never replaced."""
        return await self.set_version_scales({version_id: scale}, owner=owner) == 1

    async def set_version_scales(
        self, scales: Mapping[int, float], *, owner: Owner = UNSCOPED
    ) -> int:
        """:meth:`set_version_scale` for each ``version id -> scale`` in one
        transaction; how many were recorded."""
        pred, owner_params = _owner_sql(owner, write=True)
        recorded = 0
        async with self._connect() as db:
            for version_id, scale in scales.items():
                cur = await db.execute(
                    "UPDATE script_versions SET export_scale=?"
                    " WHERE id=? AND export_scale IS NULL"
                    f" AND project_id IN (SELECT id FROM projects WHERE {pred})",
                    (scale, version_id, *owner_params),
                )
                recorded += cur.rowcount
            await db.commit()
        return recorded

    async def list_versions(
        self, project_id: int, *, owner: Owner = UNSCOPED
    ) -> list[ScriptVersion]:
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT script_versions.* FROM script_versions"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE script_versions.project_id=? AND {pred} ORDER BY script_versions.id",
                    (project_id, *params),
                )
            ).fetchall()
        return [_version(r) for r in rows]

    async def get_version(
        self, version_id: int, *, owner: Owner = UNSCOPED
    ) -> ScriptVersion | None:
        """One version by id, or ``None`` when this owner cannot see it.

        A version is addressed by its own id with no project in the URL, so the
        project it belongs to — and therefore who owns it — is reached by the
        join rather than supplied by the caller. Guessing an integer is the
        cheapest attack there is against a bare-id route, and this is where it
        stops.
        """
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT script_versions.* FROM script_versions"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE script_versions.id=? AND {pred}",
                    (version_id, *params),
                )
            ).fetchone()
        return _version(row) if row else None

    async def list_candidate_versions(
        self, winner_version_id: int, *, owner: Owner = UNSCOPED
    ) -> list[ScriptVersion]:
        """The losing candidate rows that lost the race to ``winner_version_id``.

        Checkpoint racing: losers are persisted as non-current versions
        flagged with ``candidate_of_version_id`` pointing at the winning sibling, so
        the surviving line's discarded alternatives stay retrievable (e.g. for a UI
        to show the race) without ever being the current version.
        """
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT script_versions.* FROM script_versions"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE script_versions.candidate_of_version_id=? AND {pred}"
                    " ORDER BY script_versions.id",
                    (winner_version_id, *params),
                )
            ).fetchall()
        return [_version(r) for r in rows]

    async def last_ok_version(
        self, project_id: int, *, owner: Owner = UNSCOPED
    ) -> ScriptVersion | None:
        """The most recent OK (successfully-built) version of a project, or None.

        Pillar 4 safety net: the "last good model" the project should
        fall back to. Losing forge candidate rows are excluded — a fallback target
        must be a real current-eligible version, never a discarded race loser.
        """
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT script_versions.* FROM script_versions"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE script_versions.project_id=? AND script_versions.ok=1"
                    f" AND script_versions.candidate_of_version_id IS NULL AND {pred}"
                    " ORDER BY script_versions.id DESC LIMIT 1",
                    (project_id, *params),
                )
            ).fetchone()
        return _version(row) if row else None

    async def set_current_version(
        self, project_id: int, version_id: int, *, owner: Owner = UNSCOPED
    ) -> bool:
        pred, params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT script_versions.id FROM script_versions"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE script_versions.id=? AND script_versions.project_id=? AND {pred}",
                    (version_id, project_id, *params),
                )
            ).fetchone()
            if not row:
                return False
            await db.execute(
                "UPDATE projects SET current_version_id=?, updated_at=? WHERE id=?",
                (version_id, _now(), project_id),
            )
            await db.commit()
        return True

    # ---- artifacts ------------------------------------------------------
    async def add_artifact(
        self, version_id: int, kind: str, path: str, *, owner: Owner = UNSCOPED
    ) -> Artifact:
        """Record an artifact file against a version.

        Raises :class:`LookupError` when this owner has no such version, for the
        same reason :meth:`add_version` does.
        """
        size = Path(path).stat().st_size
        pred, params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            # The part number is assigned here rather than accepted as an
            # argument, so this method is the only place one can come from and
            # no caller can choose a value that collides. It is computed inside
            # the INSERT so that counting and writing cannot be separated.
            cur = await db.execute(
                "INSERT INTO artifacts(version_id,kind,path,bytes,part)"
                " SELECT ?,?,?,?,("
                "  SELECT COALESCE(MAX(part),-1)+1 FROM artifacts"
                "  WHERE version_id=? AND kind=?"
                " ) FROM script_versions"
                " JOIN projects ON projects.id = script_versions.project_id"
                f" WHERE script_versions.id=? AND {pred}",
                (version_id, kind, str(path), size, version_id, kind, version_id, *params),
            )
            if cur.rowcount == 0:
                raise LookupError(f"no version {version_id} for this owner")
            row = await (
                await db.execute("SELECT part FROM artifacts WHERE id=?", (cur.lastrowid,))
            ).fetchone()
            await db.commit()
            return Artifact(cur.lastrowid, version_id, kind, str(path), size, row["part"])

    async def list_artifacts(self, version_id: int, *, owner: Owner = UNSCOPED) -> list[Artifact]:
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT artifacts.* FROM artifacts"
                    " JOIN script_versions ON script_versions.id = artifacts.version_id"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE artifacts.version_id=? AND {pred} ORDER BY artifacts.id",
                    (version_id, *params),
                )
            ).fetchall()
        return [_artifact(r) for r in rows]

    async def get_artifact(
        self, version_id: int, kind: str, *, owner: Owner = UNSCOPED
    ) -> Artifact | None:
        """The first artifact of a kind, or ``None`` when this owner cannot see it.

        The download routes hand back file bytes addressed by a bare version id,
        which makes this the narrowest place a guessed integer could turn into
        somebody else's geometry. Ownership is reached by joining twice, because
        an artifact knows its version and a version knows its project.

        **Which one, when there are several.** Part 0, deterministically. This
        used to order by descending id, so the answer was whichever row had been
        written last — an ordering nothing chose and nothing could rely on. A
        caller that wants a specific one asks :meth:`get_artifact_part`, and a
        caller that wants them all asks :meth:`list_artifacts`; "the first part"
        is the answer that is stable and that a single-file version already gave.
        """
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT artifacts.* FROM artifacts"
                    " JOIN script_versions ON script_versions.id = artifacts.version_id"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE artifacts.version_id=? AND artifacts.kind=? AND {pred}"
                    " ORDER BY artifacts.part ASC, artifacts.id ASC LIMIT 1",
                    (version_id, kind, *params),
                )
            ).fetchone()
        return _artifact(row) if row else None

    async def get_artifact_part(
        self, version_id: int, kind: str, part: int, *, owner: Owner = UNSCOPED
    ) -> Artifact | None:
        """One named part of a kind, or ``None`` when it does not exist here.

        Scoped by the same double join as :meth:`get_artifact`, and for the same
        reason: this is reached from a download route carrying two integers a
        stranger could guess.
        """
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT artifacts.* FROM artifacts"
                    " JOIN script_versions ON script_versions.id = artifacts.version_id"
                    " JOIN projects ON projects.id = script_versions.project_id"
                    f" WHERE artifacts.version_id=? AND artifacts.kind=?"
                    f" AND artifacts.part=? AND {pred}",
                    (version_id, kind, part, *params),
                )
            ).fetchone()
        return _artifact(row) if row else None

    async def thumbnail_version_ids(
        self, project_ids: Sequence[int], *, owner: Owner = UNSCOPED
    ) -> dict[int, int]:
        """Map each project id to the version that actually carries its thumbnail.

        A catalog item's thumbnail is baked onto one specific version at load
        time, so this — not ``projects.current_version_id`` — is what a thumbnail
        URL has to name; the two diverge the moment the current version moves.
        Projects without a thumbnail artifact are simply absent from the result.
        """
        ids = list(dict.fromkeys(project_ids))
        if not ids:
            return {}
        found: dict[int, int] = {}
        pred, owner_params = _owner_sql(owner)
        async with self._connect() as db:
            # Chunked: callers size this by the whole catalog ledger, and SQLite's
            # host-parameter cap is only 999 on some builds.
            for start in range(0, len(ids), _SQL_IN_CHUNK):
                chunk = ids[start : start + _SQL_IN_CHUNK]
                placeholders = ",".join("?" * len(chunk))
                rows = await (
                    await db.execute(
                        # Bare columns alongside a lone MAX() come from the
                        # matching row in SQLite, so this picks the newest
                        # thumbnail artifact per project. Newest on purpose: a
                        # project re-baked keeps showing the picture it last
                        # produced, and the older rows are history rather than
                        # pieces of one image.
                        "SELECT v.project_id AS project_id, a.version_id AS version_id, MAX(a.id) "
                        "FROM artifacts a JOIN script_versions v ON v.id = a.version_id "
                        "JOIN projects ON projects.id = v.project_id "
                        f"WHERE a.kind = 'thumbnail' AND v.project_id IN ({placeholders}) "
                        f"AND {pred} "
                        "GROUP BY v.project_id",
                        (*chunk, *owner_params),
                    )
                ).fetchall()
                found.update({r["project_id"]: r["version_id"] for r in rows})
        return found

    async def all_artifact_paths(self) -> set[str]:
        """Every artifact path on record, for any owner.

        Deliberately unscoped and deliberately not on the scoped view: its only
        caller is :meth:`sweep_orphans`, whose whole job is to compare the set of
        referenced files against what is on disk. Scoped, it would report every
        other owner's files as unreferenced and delete them.
        """
        async with self._connect() as db:
            rows = await (await db.execute("SELECT path FROM artifacts")).fetchall()
        return {r["path"] for r in rows}

    # ---- chat sessions + messages ---------------------------
    async def get_or_create_session(
        self, project_id: int, *, owner: Owner = UNSCOPED
    ) -> ChatSession:
        """Return the project's single chat session, creating it if absent.

        The UNIQUE(project_id) constraint enforces the one-session-per-project
        invariant; this method is the idempotent accessor for it.

        Raises :class:`LookupError` when this owner has no such project. It has
        to: a session id is the key to a whole transcript, and handing one back
        for somebody else's project would be handing over the conversation.

        The two halves ask different questions on purpose. Finding an existing
        session is a read, so it reaches the build's rows — which is what lets
        anybody clone a catalogue item and carry its conversation across.
        Creating one is a write, so it does not: a project you may read but not
        change is not a project you may start a transcript on.
        """
        read_pred, read_params = _owner_sql(owner)
        write_pred, write_params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT chat_sessions.* FROM chat_sessions"
                    " JOIN projects ON projects.id = chat_sessions.project_id"
                    f" WHERE chat_sessions.project_id=? AND {read_pred}",
                    (project_id, *read_params),
                )
            ).fetchone()
            if row:
                return _session(row)
            ts = _now()
            cur = await db.execute(
                "INSERT INTO chat_sessions(project_id, created_at, updated_at)"
                f" SELECT ?,?,? WHERE EXISTS (SELECT 1 FROM projects WHERE id=? AND {write_pred})",
                (project_id, ts, ts, project_id, *write_params),
            )
            if cur.rowcount == 0:
                raise LookupError(f"no project {project_id} for this owner")
            await db.commit()
            return ChatSession(cur.lastrowid, project_id, ts, ts)

    async def add_message(
        self,
        session_id: int,
        role: str,
        content: str | None,
        status: str = "ok",
        error: str | None = None,
        version_id: int | None = None,
        blocks: list[ContentBlock] | None = None,
        *,
        owner: Owner = UNSCOPED,
        created_at: str | None = None,
    ) -> ChatMessage:
        """Append a message to a session.

        ``created_at`` is now unless given, as for :meth:`add_version`.

        Raises :class:`LookupError` when this owner has no such session — a
        session id addresses a transcript with no project in sight, so it is
        checked here rather than assumed to have come from a scoped lookup.
        """
        ts = created_at or _now()
        blocks = blocks or []
        blocks_json = _blocks_to_json(blocks)
        pred, owner_params = _owner_sql(owner, write=True)
        async with self._connect() as db:
            seq_row = await (
                await db.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS m FROM chat_messages WHERE session_id=?",
                    (session_id,),
                )
            ).fetchone()
            seq = int(seq_row["m"]) + 1
            cur = await db.execute(
                "INSERT INTO chat_messages"
                "(session_id,seq,role,content,blocks_json,status,error,version_id,created_at)"
                " SELECT ?,?,?,?,?,?,?,?,? FROM chat_sessions"
                " JOIN projects ON projects.id = chat_sessions.project_id"
                f" WHERE chat_sessions.id=? AND {pred}",
                (
                    session_id,
                    seq,
                    role,
                    content,
                    blocks_json,
                    status,
                    error,
                    version_id,
                    ts,
                    session_id,
                    *owner_params,
                ),
            )
            if cur.rowcount == 0:
                raise LookupError(f"no chat session {session_id} for this owner")
            await db.execute("UPDATE chat_sessions SET updated_at=? WHERE id=?", (ts, session_id))
            await db.commit()
            return ChatMessage(
                cur.lastrowid, session_id, seq, role, content, status, error, version_id, ts, blocks
            )

    async def update_message(
        self,
        message_id: int,
        *,
        status: str | None = None,
        error: str | None = None,
        version_id: int | None = None,
        content: str | None = None,
        blocks: list[ContentBlock] | None = None,
        owner: Owner = UNSCOPED,
    ) -> ChatMessage | None:
        """Patch the supplied fields of a message; ``None`` args are left untouched.

        A message is two joins away from an owner — message to session to
        project — and is addressed by its own id alone, so both hops are made
        here. Somebody else's message answers ``None``, the same as one that
        does not exist.
        """
        sets, params = [], []
        if status is not None:
            sets.append("status=?")
            params.append(status)
        if error is not None:
            sets.append("error=?")
            params.append(error)
        if version_id is not None:
            sets.append("version_id=?")
            params.append(version_id)
        if content is not None:
            sets.append("content=?")
            params.append(content)
        if blocks is not None:
            sets.append("blocks_json=?")
            params.append(_blocks_to_json(blocks))
        pred, owner_params = _owner_sql(owner)
        write_pred, write_params = _owner_sql(owner, write=True)
        # A correlated EXISTS rather than a join, because SQLite's UPDATE has no
        # FROM clause; the reach to the owner is the same two hops either way.
        writable = (
            "EXISTS (SELECT 1 FROM chat_sessions"
            " JOIN projects ON projects.id = chat_sessions.project_id"
            f" WHERE chat_sessions.id = chat_messages.session_id AND {write_pred})"
        )
        async with self._connect() as db:
            if sets:
                cur = await db.execute(
                    f"UPDATE chat_messages SET {', '.join(sets)} WHERE id=? AND {writable}",
                    (*params, message_id, *write_params),
                )
                await db.commit()
                if cur.rowcount == 0:
                    return None
            row = await (
                await db.execute(
                    "SELECT chat_messages.* FROM chat_messages"
                    " JOIN chat_sessions ON chat_sessions.id = chat_messages.session_id"
                    " JOIN projects ON projects.id = chat_sessions.project_id"
                    f" WHERE chat_messages.id=? AND {pred}",
                    (message_id, *owner_params),
                )
            ).fetchone()
        return _message(row) if row else None

    async def settle_interrupted_turns(self, *, before: str, note: str) -> list[int]:
        """Settle every assistant reply left ``pending`` from before ``before``.

        Each is settled ``interrupted``, with ``note`` as its error and its closing
        text. It links no version and moves none: nothing records which version, if
        any, was the dead turn's, and a reply left pending for days sits under a
        project whose user may have chosen another since. Unscoped, for startup,
        where nobody is signed in. Returns the ids of the replies it settled.

        A reply whose stored blocks are not readable settles too, keeping them as
        they are, so one bad row cannot stop the rest on every start, and settling
        it does not paper over a corrupt row that reading it reports.
        """
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT id, blocks_json FROM chat_messages"
                    " WHERE role='assistant' AND status='pending' AND created_at < ?",
                    (before,),
                )
            ).fetchall()
        settled: list[int] = []
        for row in rows:
            try:
                blocks_json = _blocks_to_json(
                    [*_blocks_from_json(row["blocks_json"]), ContentBlock.of_text(note)]
                )
            # RecursionError as well: a corrupt column can nest deeper than the
            # decoder will follow.
            except (ValueError, TypeError, RecursionError):
                logger.warning(
                    "chat reply %s has unreadable blocks; settling it without its note",
                    row["id"],
                )
                blocks_json = row["blocks_json"]
            async with self._connect() as db:
                cur = await db.execute(
                    "UPDATE chat_messages SET status='interrupted', error=?, blocks_json=?"
                    " WHERE id=? AND status='pending'",
                    (note, blocks_json, row["id"]),
                )
                await db.commit()
            if cur.rowcount:
                settled.append(row["id"])
        return settled

    async def list_messages(self, session_id: int, *, owner: Owner = UNSCOPED) -> list[ChatMessage]:
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT chat_messages.* FROM chat_messages"
                    " JOIN chat_sessions ON chat_sessions.id = chat_messages.session_id"
                    " JOIN projects ON projects.id = chat_sessions.project_id"
                    f" WHERE chat_messages.session_id=? AND {pred} ORDER BY chat_messages.seq",
                    (session_id, *params),
                )
            ).fetchall()
        return [_message(r) for r in rows]

    async def get_message(
        self, session_id: int, message_id: int, *, owner: Owner = UNSCOPED
    ) -> ChatMessage | None:
        """One message of a session, or ``None``.

        Both ids are required and both are in the WHERE clause, so a message that
        belongs to another session is not found rather than returned — the scoping
        is the same join ``list_messages`` uses, not a filter applied afterwards.
        It exists because a caller wanting one row should not have to parse every
        block of every message in the session to find it, which is what reading a
        single attachment did before.
        """
        pred, params = _owner_sql(owner)
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT chat_messages.* FROM chat_messages"
                    " JOIN chat_sessions ON chat_sessions.id = chat_messages.session_id"
                    " JOIN projects ON projects.id = chat_sessions.project_id"
                    f" WHERE chat_messages.session_id=? AND chat_messages.id=? AND {pred}",
                    (session_id, message_id, *params),
                )
            ).fetchone()
        return _message(row) if row else None

    # ---- knowledge base + vector index ----------------------
    async def add_kb_entry(
        self,
        nl_intent: str,
        code: str,
        embedding: list[float],
        *,
        params: dict | None = None,
        geometry_signature: dict | None = None,
        provenance: dict | None = None,
        owner: Owner = UNSCOPED,
    ) -> KBEntry:
        """Insert one owner-scoped, cross-project KB entry and return it.

        ``embedding`` is the dense vector (e.g. from ``ChatProvider.embed``) used
        for similarity retrieval; the JSON fields capture the structured params,
        geometry signature (bbox/volume/feature tags) and provenance (project,
        version_id, metrics).

        ``owner`` is whose work this was distilled from. It is written here
        rather than derived from ``provenance`` because provenance is free-form
        and outlives the project it names — the entry has to answer "whose" on
        its own, long after the project it came from was deleted.
        """
        ts = _now()
        params = params or {}
        signature = geometry_signature or {}
        prov = provenance or {}
        mine = acting_owner(owner)
        async with self._connect() as db:
            cur = await db.execute(
                "INSERT INTO kb_entries"
                "(nl_intent,code,params_json,signature_json,provenance_json,"
                "embedding_json,created_at,owner) VALUES (?,?,?,?,?,?,?,?)",
                (
                    nl_intent,
                    code,
                    json.dumps(params) if params else None,
                    json.dumps(signature) if signature else None,
                    json.dumps(prov) if prov else None,
                    json.dumps(embedding),
                    ts,
                    mine,
                ),
            )
            await db.commit()
            return KBEntry(
                cur.lastrowid, nl_intent, code, embedding, ts, params, signature, prov, mine
            )

    async def get_kb_entry(self, entry_id: int, *, owner: Owner = UNSCOPED) -> KBEntry | None:
        pred, params = _owner_sql(owner, "kb_entries.owner")
        async with self._connect() as db:
            row = await (
                await db.execute(
                    f"SELECT * FROM kb_entries WHERE id=? AND {pred}", (entry_id, *params)
                )
            ).fetchone()
        return _kb_entry(row) if row else None

    async def list_kb_entries(self, *, owner: Owner = UNSCOPED) -> list[KBEntry]:
        """One owner's KB entries (cross-project, within that owner), oldest first."""
        pred, params = _owner_sql(owner, "kb_entries.owner")
        async with self._connect() as db:
            rows = await (
                await db.execute(f"SELECT * FROM kb_entries WHERE {pred} ORDER BY id", params)
            ).fetchall()
        return [_kb_entry(r) for r in rows]

    async def query_kb_by_vector(
        self,
        embedding: list[float],
        top_k: int = 5,
        *,
        owner: Owner = UNSCOPED,
    ) -> list[tuple[KBEntry, float]]:
        """Brute-force cosine top-k over this owner's stored vectors (PoC-scale index).

        Returns ``(entry, score)`` pairs sorted by descending similarity. The
        candidate set is cross-project *within one owner* — sufficient at PoC
        scale; swap for a real ANN index later if needed.

        The scope is the load-bearing part rather than an afterthought. What
        comes back here is fed to the model as grounding, so an unscoped
        candidate set would quote one person's code into another person's
        generation — not a listing leak but their actual work, arriving as if
        the engine had thought of it.
        """
        entries = await self.list_kb_entries(owner=owner)
        scored = [(e, cosine_similarity(embedding, e.embedding)) for e in entries]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    # ---- a version's stored solid ----------------------------
    async def keep_version_solid(
        self,
        version_id: int,
        solids: SolidStore,
        source: Path,
        *,
        recipe: str,
        params: Mapping[str, Any],
        types: Mapping[str, str],
        built_on: str | None,
        owner: Owner = UNSCOPED,
    ) -> str:
        """Store the solid ``version_id`` was built as, and make it the version's root.

        ``source`` holds that solid, built from ``recipe`` with ``params`` on the
        toolchain ``built_on``, as :func:`cadless.solid_store.store_solid` takes it. The
        node is held for the version, as ``version:<id>``, and its key recorded as the
        version's ``root_key``; the key is returned.

        Scoped where the node rows are not: storing is open to a request only
        for a version its owner may write, which is asked before anything is
        stored or measured. The node itself is still the installation's.

        The root and the hold are recorded as part of the put, so a caller
        cancelled once the solid is being stored -- a shutdown, say -- waits for
        them as it waits for the solid, and no node is left stored with nothing
        holding it.

        Raises :class:`LookupError` when this owner has no such version, or
        where the version or the node is gone by the time it is recorded; and
        whatever storing the solid raises. A node stored for a version that is
        gone by then -- its project deleted meanwhile -- is retired as it is
        raised, unless another version holds it or an item is keyed by it, when
        it is kept: nothing else would ever let go of it.
        """
        # Imported here: the solid store's module imports this one.
        from cadless.solid_store import retire_solid, store_solid  # noqa: PLC0415

        await self._writable_version(version_id, owner)

        async def record(stored: Stored) -> None:
            async with self._connect() as db:
                # The node is asked for again in the write: it can be retired
                # between the store and here, and a root naming a node that is
                # gone would be recorded for good. A version gone since updates
                # no row either.
                cur = await db.execute(
                    "UPDATE script_versions SET root_key = ? WHERE id = ?"
                    " AND EXISTS (SELECT 1 FROM nodes WHERE key = ?)",
                    (stored.key, version_id, stored.key),
                )
                recorded = cur.rowcount > 0
                if recorded:
                    await db.execute(
                        "INSERT OR IGNORE INTO node_owners (key, owner) VALUES (?, ?)",
                        (stored.key, f"{_VERSION_HOLDER}{version_id}"),
                    )
                    await db.commit()
            if not recorded:
                await retire_solid(self, solids, stored.key, unless_held=True)
                raise LookupError(f"version {version_id} or the node {stored.key} is gone")

        stored = await store_solid(
            self,
            solids,
            source,
            recipe=recipe,
            params=params,
            types=types,
            built_on=built_on,
            then=record,
        )
        return stored.key

    async def keep_version_tree(
        self,
        version_id: int,
        solids: SolidStore,
        sources: Sequence[Path],
        parts: Sequence[Mapping[str, Any]],
        *,
        recipe: str,
        params: Mapping[str, Any],
        types: Mapping[str, str],
        built_on: str | None,
        owner: Owner = UNSCOPED,
    ) -> str:
        """Store the build of several parts ``version_id`` was built as, and make it the version's root.

        ``sources`` holds each distinct solid of the build, by its number, built on the
        toolchain ``built_on``, as :func:`cadless.solid_store.store_solid` takes one,
        and ``parts`` its layout, as :func:`cadless.members.kit_record` reads it. Each
        solid is stored as a part of ``recipe`` by
        :func:`cadless.solid_store.store_parts`, and the build's members nodes are
        written over them as :func:`cadless.members.build_nodes` gives them, with a row
        for each member. Every node is held for the version, as ``version:<id>``, and
        the root's key recorded as its ``root_key``; the key is returned. Each
        members node is then given its merged coarse mesh, best effort, by
        :func:`~cadless.solid_store.store_merged`.

        Scoped as :meth:`keep_version_solid` is. The members nodes, their rows,
        their holds and the root are written in one transaction that finds the
        version and every part still there, so a version records a root only
        with everything under it.

        Raises :class:`~cadless.solid_store.SolidRefused`, before any part is
        stored, where the version keeps no part list, where ``parts`` does not
        lay out the parts that list names -- the same names, under the same
        paths, in the same colours, in the same order -- or where it makes more
        nodes than :data:`cadless.members.MAX_NODES`.
        Raises :class:`LookupError` when this owner has no such version, or
        where the version or a part is gone by the time it is recorded; and
        whatever :func:`~cadless.solid_store.store_parts` raises. Where anything
        raises, the version
        lets go of what it held, and each part it stored is retired unless
        another holds it or an item is keyed by it. A caller cancelled between
        two parts leaves those stored so far held for the version, so they go
        with it.
        """
        # Imported here: the solid store's module imports this one.
        from cadless.members import MAX_NODES, build_nodes, node_count  # noqa: PLC0415
        from cadless.solid_store import (  # noqa: PLC0415
            SolidRefused,
            retire_solid,
            store_merged,
            store_parts,
        )

        await self._writable_version(version_id, owner)
        # Both come from the build; the part list is what the version shows, so
        # a layout of other parts would be a root for something it never names.
        kept = await self._kept_parts(version_id)
        if kept is None:
            raise SolidRefused("the build's version keeps no part list")
        if _as_listed(parts) != _as_listed(kept):
            raise SolidRefused("the build's layout does not lay out its version's part list")
        if node_count(parts) > MAX_NODES:
            raise SolidRefused(f"the build's layout makes more than {MAX_NODES} nodes")
        holder = f"{_VERSION_HOLDER}{version_id}"
        # Each part as it is stored, before it is held: one stored for a version
        # gone by then is let go of with the rest.
        held: list[str] = []

        async def hold(stored: Stored) -> None:
            held.append(stored.key)
            async with self._connect() as db:
                await db.execute("BEGIN IMMEDIATE")
                if not await _version_and_nodes_there(db, version_id, [stored.key]):
                    raise LookupError(f"version {version_id} or the node {stored.key} is gone")
                await db.execute(
                    "INSERT OR IGNORE INTO node_owners (key, owner) VALUES (?, ?)",
                    (stored.key, holder),
                )
                await db.commit()

        try:
            await store_parts(
                self,
                solids,
                sources,
                recipe=recipe,
                params=params,
                types=types,
                built_on=built_on,
                then=hold,
                layout=parts,
            )
            # Off the event loop: a layout may hold thousands of groups.
            built = await asyncio.to_thread(build_nodes, parts, held)
            async with self._connect() as db:
                await db.execute("BEGIN IMMEDIATE")
                if not await _version_and_nodes_there(db, version_id, held):
                    raise LookupError(f"version {version_id} or one of its parts is gone")
                now = _now()
                await db.executemany(
                    "INSERT OR IGNORE INTO nodes (key, kind, doc_json, created_at, used_at)"
                    " VALUES (?, 'members', ?, ?, ?)",
                    [
                        (node.key, json.dumps(node.document, sort_keys=True), now, now)
                        for node in built.nodes
                    ],
                )
                await db.executemany(
                    "INSERT OR IGNORE INTO node_members (parent_key, name, child_key, placement_json)"
                    " VALUES (?, ?, ?, ?)",
                    [
                        (row.parent, row.name, row.child, json.dumps(list(row.pose)))
                        for row in built.rows
                    ],
                )
                await db.executemany(
                    "INSERT OR IGNORE INTO node_owners (key, owner) VALUES (?, ?)",
                    [(node.key, holder) for node in built.nodes],
                )
                await db.execute(
                    "UPDATE script_versions SET root_key = ? WHERE id = ?", (built.root, version_id)
                )
                await db.commit()
        except Exception:
            async with self._connect() as db:
                await db.executemany(
                    "DELETE FROM node_owners WHERE key = ? AND owner = ?",
                    [(key, holder) for key in held],
                )
                await db.commit()
            for key in held:
                # Each tried whatever became of the one before: a part left with
                # no holder is one nothing would ever let go of.
                try:
                    await retire_solid(self, solids, key, unless_held=True)
                except Exception:
                    logger.warning("could not let go of the part %s", key, exc_info=True)
            raise
        # Once the tree is the version's: a viewer draws each members node by one
        # coarse mesh before its members arrive, and a node with none is still drawn.
        await store_merged(self, solids, {node.key: node.document for node in built.nodes})
        return built.root

    async def _kept_parts(self, version_id: int) -> list[dict] | None:
        """The part list the version ``version_id`` keeps, or ``None`` where it keeps none."""
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT parts_json FROM script_versions WHERE id = ?", (version_id,)
                )
            ).fetchone()
        if row is None or not row[0]:
            return None
        return parts_record(json.loads(row[0]))

    # ---- a version's tree of nodes ----------------------------
    async def version_tree(self, version_id: int, *, owner: Owner = UNSCOPED) -> Node | None:
        """The tree of nodes the version ``version_id`` is, read from its ``root_key``.

        ``None`` where the version records no root. Read on the version's read
        rules, so a version anyone may read shows its tree to them: the nodes
        themselves are the installation's and say nothing of who built them.

        Raises :class:`LookupError` when this owner cannot read the version,
        and where a node under the root is gone or the tree reaches more nodes
        or deeper than a build may: a tree that cannot be read whole cannot be
        changed as a whole.
        """
        # Imported here: the tree's module reaches this one through the closure.
        from cadless.node_tree import (  # noqa: PLC0415
            LeafNode,
            Member,
            MembersNode,
            with_tree_steps,
        )

        version = await self.get_version(version_id, owner=owner)
        if version is None:
            raise LookupError(f"no version {version_id} for this owner")
        if version.root_key is None:
            return None
        read: dict[str, Node] = {}
        async with self._connect() as db:

            async def node(key: str, depth: int) -> Node:
                if key in read:
                    return read[key]
                if depth > _TREE_DEPTH or len(read) >= _TREE_NODES:
                    raise LookupError("the tree reaches more nodes, or deeper, than a build may")
                row = await (
                    await db.execute(
                        "SELECT kind, doc_json, recipe, params_json FROM nodes WHERE key = ?",
                        (key,),
                    )
                ).fetchone()
                if row is None:
                    raise LookupError(f"the node {key} under version {version_id} is gone")
                doc = json.loads(row["doc_json"])
                if row["kind"] == "members":
                    members = []
                    for entry in doc["members"]:
                        color = entry.get("color")
                        members.append(
                            Member(
                                entry["name"],
                                await node(entry["key"], depth + 1),
                                tuple(entry["pose"]),
                                None if color is None else tuple(color),
                            )
                        )
                    made: Node = MembersNode(key, tuple(members))
                else:
                    params = json.loads(row["params_json"]) if row["params_json"] else {}
                    made = LeafNode(
                        key,
                        row["recipe"] if row["kind"] == "solid" else None,
                        params.get("values", {}),
                        params.get("types"),
                        doc.get("part"),
                        _part_at(doc),
                    )
                read[key] = made
                return made

            tree = await node(version.root_key, 0)
            row = await (
                await db.execute(
                    "SELECT steps_json FROM script_versions WHERE id = ?", (version_id,)
                )
            ).fetchone()
        recorded = json.loads(row["steps_json"]) if row and row["steps_json"] else None
        return with_tree_steps(tree, recorded)

    async def merge_version_meshes(
        self, version_id: int, solids: SolidStore, *, owner: Owner = UNSCOPED
    ) -> list[str]:
        """Give each members node of the version ``version_id`` its merged coarse mesh;
        the keys given one.

        Read through the version as a scene reads it (:meth:`version_nodes`), so
        the nodes merged are the ones a viewer is sent. Best effort, as for a
        kept build: the version is saved already, so nothing is raised. Nothing
        is merged where this owner cannot read the version; where its tree is
        past what a scene describes, or the merge fails, that is logged and the
        nodes are drawn member by member.
        """
        # Imported here: the solid store's module imports this one.
        from cadless.members import MAX_NODES  # noqa: PLC0415
        from cadless.solid_store import store_merged  # noqa: PLC0415

        try:
            found = await self.version_nodes(version_id, most=MAX_NODES + MAX_PARTS, owner=owner)
            if found is None:
                return []
            _root, nodes = found
            documents = {key: node.doc for key, node in nodes.items() if node.kind == "members"}
            return await store_merged(self, solids, documents) if documents else []
        except OverflowError as past:
            logger.info("no merged coarse meshes for version %s: %s", version_id, past)
        except Exception:
            # Not passed on: the version is saved, and an error now would have
            # its caller tell a client the change was not made.
            logger.warning(
                "version %s's merged coarse meshes could not be stored", version_id, exc_info=True
            )
        return []

    async def build_version_tree(
        self,
        version_id: int,
        items: Mapping[str, Any],
        root: str,
        *,
        solids: SolidStore,
        export_dir: str,
        scale: float = 1.0,
        owner: Owner = UNSCOPED,
    ) -> ExecResult:
        """Build the closure ``root`` heads in ``items`` into ``export_dir``, as a change to ``version_id``.

        As :func:`cadless.closure.build_closure` builds it, each leaf the store
        holds read rather than built, and each it builds stored; its files
        exported at ``scale``, the version's build scale. Scoped as a
        write: a request may build only as a change to a version its owner may
        write, which is asked before anything is keyed, read or built.

        Raises :class:`LookupError` when this owner may not write the version,
        and :class:`~cadless.closure.ClosureRefused` where the closure cannot
        be built as given.
        """
        # Imported here: the closure's module imports this one.
        from cadless.closure import build_closure  # noqa: PLC0415

        await self._writable_version(version_id, owner)
        return await build_closure(
            items, root, store=self, solids=solids, export_dir=export_dir, scale=scale
        )

    async def build_project_tree(
        self,
        project_id: int,
        items: Mapping[str, Any],
        root: str,
        *,
        solids: SolidStore,
        export_dir: str,
        owner: Owner = UNSCOPED,
    ) -> ExecResult:
        """Build the closure ``root`` heads in ``items`` into ``export_dir``, for a new
        version of ``project_id`` that changes none before it.

        As :meth:`build_version_tree`, scoped as a write to the project: raises
        :class:`LookupError` when this owner may not write it, before anything is
        keyed, read or built.
        """
        from cadless.closure import build_closure  # noqa: PLC0415

        await self._writable_project(project_id, owner)
        return await build_closure(items, root, store=self, solids=solids, export_dir=export_dir)

    async def parents_first(self, keys: Sequence[str]) -> list[str]:
        """``keys`` once each, every node after each of them it is a member of."""
        wanted = list(dict.fromkeys(keys))
        among = set(wanted)
        holders: dict[str, set[str]] = {key: set() for key in wanted}
        async with self._connect() as db:
            for start in range(0, len(wanted), _SQL_IN_CHUNK):
                some = wanted[start : start + _SQL_IN_CHUNK]
                cursor = await db.execute(
                    "SELECT parent_key, child_key FROM node_members"
                    f" WHERE parent_key IN ({','.join('?' * len(some))})",
                    some,
                )
                # Row by row: a node of a large build has thousands of members,
                # and only those among the keys are wanted.
                async for parent, child in cursor:
                    if child in among and child != parent:
                        holders[child].add(parent)
        members: dict[str, list[str]] = {key: [] for key in wanted}
        for child, parents in holders.items():
            for parent in parents:
                members[parent].append(child)
        waiting = {key: len(holders[key]) for key in wanted}
        ordered = [key for key in wanted if not waiting[key]]
        for key in ordered:  # grows as each member's last holder is placed
            for child in members[key]:
                waiting[child] -= 1
                if not waiting[child]:
                    ordered.append(child)
        # None holds itself through others -- a node's key is made of its
        # members' -- but none is dropped if one did.
        return ordered + [key for key in wanted if waiting[key]]

    async def _writable_project(self, project_id: int, owner: Owner) -> None:
        """Raise :class:`LookupError` unless ``owner`` may write the project ``project_id``."""
        pred, owner_params = _owner_sql(owner, write=True)
        mine = f"SELECT 1 FROM projects WHERE projects.id = ? AND {pred}"
        async with self._connect() as db:
            found = await (await db.execute(mine, (project_id, *owner_params))).fetchone()
        if found is None:
            raise LookupError(f"no project {project_id} for this owner")

    async def _writable_version(self, version_id: int, owner: Owner) -> None:
        """Raise :class:`LookupError` unless ``owner`` may write the version ``version_id``."""
        pred, owner_params = _owner_sql(owner, write=True)
        mine = (
            "SELECT 1 FROM script_versions JOIN projects ON projects.id ="
            f" script_versions.project_id WHERE script_versions.id = ? AND {pred}"
        )
        async with self._connect() as db:
            found = await (await db.execute(mine, (version_id, *owner_params))).fetchone()
        if found is None:
            raise LookupError(f"no version {version_id} for this owner")

    # ---- the solid store's rows ----------------------------
    # Installation-wide: a node is content under the key the engine computed for
    # it, never a person's, and no route reaches these. The files themselves are
    # cadless.solid_store's; these rows only index them.
    async def record_solid_node(
        self,
        key: str,
        *,
        doc: Mapping[str, Any],
        recipe: str,
        params: Mapping[str, Any],
        blobs: Sequence[Blob],
    ) -> None:
        """Record the solid stored under ``key`` and its files.

        A node already recorded keeps its row, as its files keep their bytes: the
        first sound write wins. Its blob rows are made to match ``blobs``, which
        are the files the store holds now, so rows left from before a retirement
        or a replacement do not describe files that are gone.
        """
        async with self._connect() as db:
            await _write_solid_rows(db, key, doc=doc, recipe=recipe, params=params, blobs=blobs)
            await db.commit()

    async def get_node(self, key: str) -> StoredNode | None:
        found = await self._nodes([key])
        return found[0] if found else None

    async def hold_node(self, key: str, owner: str) -> None:
        """Record that ``owner`` holds ``key``. A recall removes a held node all the same.

        Raises ``ValueError`` for an empty owner and ``LookupError`` where no
        node is recorded under ``key``.
        """
        if not owner:
            raise ValueError("a node is held by someone: the owner is empty")
        async with self._connect() as db:
            found = await (await db.execute("SELECT 1 FROM nodes WHERE key = ?", (key,))).fetchone()
            if found is None:
                raise LookupError(f"no node is stored under {key}")
            await db.execute(
                "INSERT OR IGNORE INTO node_owners (key, owner) VALUES (?, ?)", (key, owner)
            )
            await db.commit()

    async def release_node(self, key: str, owner: str) -> None:
        async with self._connect() as db:
            await db.execute("DELETE FROM node_owners WHERE key = ? AND owner = ?", (key, owner))
            await db.commit()

    # ---- the format-2 store's holds ---------------------------------------
    # Who holds each key a format-2 import kept, and what it cost them. The files
    # are kept elsewhere; these rows decide who sees a key and when nobody holds
    # it any longer. Keyed by the principal's key, never by visibility: a hold is
    # one person's, and no one else's view of it.
    async def hold_imported(self, sizes: Mapping[str, int], *, owner: str) -> list[str]:
        """Record that ``owner`` holds each key of ``sizes`` (key -> bytes kept); the
        keys it did not hold before, in the order given."""
        if not owner:
            raise ValueError("an imported item is held by someone: the owner is empty")
        added: list[str] = []
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            for key, size in sizes.items():
                cur = await db.execute(
                    "INSERT OR IGNORE INTO imported_holds (key, owner, bytes) VALUES (?, ?, ?)",
                    (key, owner, size),
                )
                if cur.rowcount > 0:
                    added.append(key)
            await db.commit()
        return added

    async def imported_held(self, *, owner: str) -> dict[str, int]:
        """Each key ``owner`` holds, with the bytes it counts against them, by key."""
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT key, bytes FROM imported_holds WHERE owner = ? ORDER BY key", (owner,)
                )
            ).fetchall()
        return {row["key"]: row["bytes"] for row in rows}

    async def release_imported(self, keys: Iterable[str], *, owner: str) -> list[str]:
        """Let go of ``owner``'s hold on each of ``keys``; the keys nobody holds now.

        A key ``owner`` did not hold is passed over, and is among those returned
        only where nobody else holds it either.
        """
        keys = list(dict.fromkeys(keys))
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            await db.executemany(
                "DELETE FROM imported_holds WHERE owner = ? AND key = ?",
                [(owner, key) for key in keys],
            )
            unheld = [
                key
                for key in keys
                if await (
                    await db.execute("SELECT 1 FROM imported_holds WHERE key = ? LIMIT 1", (key,))
                ).fetchone()
                is None
            ]
            await db.commit()
        return unheld

    async def imported_totals(self) -> tuple[int, int]:
        """How many holds there are, and the bytes they count, a key held twice twice.

        Installation-wide: the format-2 store's caps are the store's, whoever
        holds what is in it. Holds rather than keys, so the total moves with the
        caller's own import whether or not anyone else holds its keys, and a
        refusal at the caps cannot be used to learn which keys are stored; it
        only ever counts more than the store holds.
        """
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT COUNT(*) AS items, COALESCE(SUM(bytes), 0) AS size FROM imported_holds"
                )
            ).fetchone()
        return row["items"], row["size"]

    async def imported_keys(self) -> set[str]:
        """Every key anyone holds. Installation-wide, for the sweep of what nobody does."""
        async with self._connect() as db:
            rows = await (await db.execute("SELECT DISTINCT key FROM imported_holds")).fetchall()
        return {row["key"] for row in rows}

    async def node_keys(self) -> set[str]:
        """The key of every node recorded."""
        async with self._connect() as db:
            return {
                row["key"] for row in await (await db.execute("SELECT key FROM nodes")).fetchall()
            }

    async def unheld_nodes(self) -> list[UnheldNode]:
        """Every node no one holds and no node places, least recently used first.

        A node's bytes leave out a members node's merged coarse mesh: that is a
        preview of what it places, made again whenever its tree is kept, not a
        solid a later build would find stored. Counted, it would keep an unheld
        members node, and with it every node it places, under the bytes the
        unheld solids may take, and that bound would stop holding.
        """
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT n.key, COALESCE(n.used_at, n.created_at) AS used_at,"
                    " (SELECT COALESCE(SUM(b.bytes), 0) FROM blobs b WHERE b.key = n.key"
                    f" AND b.lod NOT LIKE '{MERGED_LOD}%') AS bytes"
                    " FROM nodes n"
                    " WHERE NOT EXISTS (SELECT 1 FROM node_owners o WHERE o.key = n.key)"
                    " AND NOT EXISTS (SELECT 1 FROM node_members m WHERE m.child_key = n.key)"
                    " ORDER BY used_at, n.key"
                )
            ).fetchall()
        return [UnheldNode(r["key"], r["bytes"], r["used_at"]) for r in rows]

    async def touch_nodes(self, keys: Iterable[str]) -> None:
        """Record that each node of ``keys`` was used now. A key with no node is passed over."""
        now = _now()
        async with self._connect() as db:
            await db.executemany(
                "UPDATE nodes SET used_at = ? WHERE key = ?", [(now, key) for key in keys]
            )
            await db.commit()

    async def record_merged(self, key: str, blob: Blob) -> bool:
        """Record ``blob`` as the merged coarse mesh of the members node ``key``; whether it was.

        Not where ``key`` is no members node by then -- retired since, its entry
        left for the sweep of entries with no rows -- and never over a row
        already there: the first mesh put in place is the one kept.
        """
        async with self._connect() as db:
            cur = await db.execute(
                "INSERT OR IGNORE INTO blobs (key, kind, lod, path, bytes, sha256)"
                " SELECT ?, ?, ?, ?, ?, ? WHERE EXISTS"
                " (SELECT 1 FROM nodes WHERE key = ? AND kind = 'members')",
                (key, blob.kind, blob.lod, blob.path, blob.bytes, blob.sha256, key),
            )
            await db.commit()
        return cur.rowcount > 0

    async def version_nodes(
        self, version_id: int, *, most: int, owner: Owner = UNSCOPED
    ) -> tuple[str, dict[str, StoredNode]] | None:
        """The root of the version ``version_id`` and every node under it, each once, by key.

        ``None`` where this owner cannot see the version, or its solid is not
        stored. The nodes are the installation's, reached here only through a
        version the owner can read. Raises ``OverflowError`` once the nodes
        read and those the next level names are past ``most``, before that
        level is read.
        """
        version = await self.get_version(version_id, owner=owner)
        if version is None or version.root_key is None:
            return None
        found: dict[str, StoredNode] = {}
        ahead = [version.root_key]
        while ahead:
            wanted = [key for key in dict.fromkeys(ahead) if key not in found]
            if len(found) + len(wanted) > most:
                raise OverflowError(f"version {version_id} holds more than {most} nodes")
            ahead = []
            for node in await self.nodes(wanted):
                found[node.key] = node
                if node.kind == "members":
                    ahead.extend(m.get("key") for m in node.doc.get("members", []))
        if version.root_key not in found:
            return None
        return version.root_key, found

    async def nodes(self, keys: Sequence[str]) -> list[StoredNode]:
        """The node recorded under each of ``keys`` that has one, read in batches."""
        found: list[StoredNode] = []
        wanted = list(dict.fromkeys(keys))
        for start in range(0, len(wanted), _SQL_IN_CHUNK):
            found += await self._nodes(wanted[start : start + _SQL_IN_CHUNK])
        return found

    async def _nodes(self, keys: Sequence[str]) -> list[StoredNode]:
        marks = ",".join("?" * len(keys))
        async with self._connect() as db:
            rows = await (
                await db.execute(f"SELECT * FROM nodes WHERE key IN ({marks})", list(keys))
            ).fetchall()
            files = await (
                await db.execute(
                    "SELECT key, kind, path, bytes, sha256, lod FROM blobs"
                    f" WHERE key IN ({marks}) ORDER BY key, kind, lod",
                    list(keys),
                )
            ).fetchall()
        blobs: dict[str, list[Blob]] = {}
        for r in files:
            blobs.setdefault(r["key"], []).append(
                Blob(r["kind"], r["path"], r["bytes"], r["sha256"], r["lod"])
            )
        return [
            StoredNode(
                key=row["key"],
                kind=row["kind"],
                doc=json.loads(row["doc_json"]),
                recipe=row["recipe"],
                params=json.loads(row["params_json"]) if row["params_json"] else {},
                created_at=row["created_at"],
                used_at=row["used_at"],
                blobs=tuple(blobs.get(row["key"], ())),
            )
            for row in rows
        ]

    async def readable_mesh(self, key: str, file: str, *, owner: Owner = UNSCOPED) -> Blob | None:
        """The blob row of the mesh ``file`` of the node ``key``, where ``owner`` may read it.

        Readable only where a version this owner can see holds the node: a key
        is content, and whoever holds a version holding it has it already, but a
        key learnt any other way -- from a version they cannot see -- reaches
        nothing. ``None`` alike where there is no such node, no such mesh or no
        such version, so the answer never says which.
        """
        readable, params = _readable_through(owner, "o")
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT b.kind, b.path, b.bytes, b.sha256, b.lod FROM blobs b"
                    " WHERE b.key = ? AND b.kind = 'glb' AND b.path = ?"
                    f" AND EXISTS (SELECT 1 FROM node_owners o{readable} WHERE o.key = b.key)",
                    (key, f"{key[:2]}/{key}/{file}", *params),
                )
            ).fetchone()
        return None if row is None else Blob(*row)

    async def downloadable_mesh(
        self, key: str, file: str, *, owner: Owner = UNSCOPED
    ) -> tuple[Blob, list[tuple[str, str | None]]] | None:
        """The blob row of the mesh ``file`` of the node ``key``, and the projects
        holding it through a version ``owner`` may read and that is not an
        unverified copy, each as its owner and its catalog item -- ``None`` for a
        project that is not one -- at most :data:`_MOST_HOLDING_ITEMS` of them;
        ``None`` where no such version holds it. The owner says whose catalogue
        an item is in, as two holders may each have an item of one id.

        A file downloaded by key is the engine's own: a copy no rebuild vouches
        for holds files nobody has checked, so it gives no reach to them, as its
        own downloads are refused. Whether a catalog item is shown only as a
        preview is not the store's to say, so the items are handed back for the
        caller to judge. ``None`` alike where there is no such node or mesh.
        """
        readable, params = _readable_through(owner, "o")
        async with self._connect() as db:
            holders = await (
                await db.execute(
                    "SELECT DISTINCT p.owner, p.catalog_item_id FROM node_owners o"
                    f"{readable} WHERE o.key = ? AND v.unverified_copy = 0"
                    # A project of the owner's own first: it settles the answer.
                    " ORDER BY p.catalog_item_id IS NOT NULL LIMIT ?",
                    (*params, key, _MOST_HOLDING_ITEMS),
                )
            ).fetchall()
            if not holders:
                return None
            row = await (
                await db.execute(
                    "SELECT kind, path, bytes, sha256, lod FROM blobs"
                    " WHERE key = ? AND kind = 'glb' AND path = ?",
                    (key, f"{key[:2]}/{key}/{file}"),
                )
            ).fetchone()
        return None if row is None else (Blob(*row), [(who, item) for who, item in holders])

    async def record_node_interface(self, key: str, interface: Mapping[str, Any]) -> None:
        """Record what the node ``key`` shows a parent: its envelope and its features.

        Read as the schema-2 item's interface before it is written, so what a
        search parses back is an interface and nothing else. Installation-wide as
        the node is: an interface is a fact about the content under the key.

        What is recorded here is what every owner holding the node is offered by
        a search, so the interface is to be derived by the engine from the item
        it describes -- a declared schema-2 interface, a measured box -- and
        never taken from a request.

        Raises ``ValueError`` for an interface that schema refuses, one with an
        envelope size that is not above zero, or one written in more than
        :data:`MOST_INTERFACE_BYTES`; and ``LookupError`` where no node is
        recorded under ``key``.
        """
        written = _written_interface(interface)
        async with self._connect() as db:
            cur = await db.execute(
                "UPDATE nodes SET interface_json = ? WHERE key = ?", (written, key)
            )
            await db.commit()
        if cur.rowcount == 0:
            raise LookupError(f"no node is stored under {key}")

    async def record_catalog_node(
        self,
        version_id: int,
        key: str,
        document: Mapping[str, Any],
        interface: Mapping[str, Any],
    ) -> None:
        """Make the opaque node ``key`` the one the catalog version ``version_id`` holds.

        The node is written unless it is there, its interface recorded as
        :meth:`record_node_interface` records one unless it has one, and it is held as
        ``version:<id>``; any other opaque node the version held is let go of,
        so a version holds one catalog node. The version's ``root_key`` is left
        as it is: an opaque node has no solid to draw or build, which every
        reader of a root expects. All in one transaction that finds the version
        still there. As :meth:`record_node_interface`, the node and its interface
        are to be derived by the engine (:mod:`cadless.catalog.catalog_node`),
        never taken from a request.

        Raises ``ValueError`` as :meth:`record_node_interface` does, and for a
        key that is not 64 lowercase hex digits; ``LookupError`` where there is
        no version ``version_id``; and ``ValueError`` where a node of another
        kind is already stored under ``key``.
        """
        if not KEY_SHAPE.match(key):
            raise ValueError(f"{key!r} is not a node key: 64 lowercase hex digits")
        written = _written_interface(interface)
        holder = f"{_VERSION_HOLDER}{version_id}"
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            if not await _version_and_nodes_there(db, version_id, []):
                raise LookupError(f"no version {version_id}")
            now = _now()
            await db.execute(
                "INSERT OR IGNORE INTO nodes (key, kind, doc_json, created_at, used_at)"
                " VALUES (?, 'opaque', ?, ?, ?)",
                (key, json.dumps(document, sort_keys=True), now, now),
            )
            kind = await (
                await db.execute("SELECT kind FROM nodes WHERE key = ?", (key,))
            ).fetchone()
            if kind is None or kind[0] != "opaque":
                raise ValueError(f"a node of another kind is stored under {key}")
            # Written once: a node is the same wherever it is held, so a second
            # version holding it neither replaces nor races the first's record.
            await db.execute(
                "UPDATE nodes SET interface_json = ? WHERE key = ? AND interface_json IS NULL",
                (written, key),
            )
            await db.execute(
                "DELETE FROM node_owners WHERE owner = ? AND key != ?"
                " AND key IN (SELECT key FROM nodes WHERE kind = 'opaque')",
                (holder, key),
            )
            await db.execute(
                "INSERT OR IGNORE INTO node_owners (key, owner) VALUES (?, ?)", (key, holder)
            )
            await db.commit()

    async def catalog_node_of(self, version_id: int) -> str | None:
        """The key of the opaque node the version ``version_id`` holds, or ``None``."""
        async with self._connect() as db:
            row = await (
                await db.execute(
                    "SELECT o.key FROM node_owners o JOIN nodes n ON n.key = o.key"
                    " WHERE o.owner = ? AND n.kind = 'opaque' ORDER BY o.key LIMIT 1",
                    (f"{_VERSION_HOLDER}{version_id}",),
                )
            ).fetchone()
        return None if row is None else row["key"]

    async def find_items(
        self,
        *,
        interface: InterfaceQuery,
        text: str | None,
        limit: int,
        after: str | None = None,
        owner: Owner = UNSCOPED,
    ) -> ItemsFound:
        """The nodes ``owner`` can read that meet ``interface`` and mention ``text``.

        ``text`` is already folded, as :func:`cadless.find_item.check_text` gives
        it. A node is readable through a version holding it of a project
        ``owner`` may read, and each result names only those projects, each by
        its newest version holding the node: two owners who built the same leaf
        hold one node, and neither learns the other's project from it. A node no
        readable version holds is never an answer.

        Only nodes ``owner`` can read are walked, those with an interface, in
        key order from past ``after``, a batch at a time; their readable holders
        are then read by key, and the batch parsed and matched off the event
        loop. The walk stops once it has one answer more than ``limit``, or once
        it has examined :data:`~cadless.find_item.MOST_NODES_SCANNED` readable
        nodes, so the interfaces one request parses, and the holders it reads,
        are bounded by that budget. Where it stops short of the end, ``more``
        says so and ``after`` is the key to go on from: the last answer's, or
        the last node examined. A search that reached the end answers ``after``
        as ``None``. Each is a key the caller can read, and no node the caller
        cannot read is counted, examined or answered: another owner's work never
        changes where a page ends or what it says, so a page tells nothing of
        which keys anyone else holds.
        """
        readable, params = _readable_through(owner, "o")
        found: list[FoundItem] = []
        scanned = 0
        last = after or ""
        async with self._connect() as db:
            while scanned < MOST_NODES_SCANNED:
                nodes = await (
                    await db.execute(
                        "SELECT n.key, n.kind, n.interface_json FROM nodes n"
                        " WHERE n.interface_json IS NOT NULL AND n.key > ?"
                        f" AND EXISTS (SELECT 1 FROM node_owners o{readable} WHERE o.key = n.key)"
                        " ORDER BY n.key LIMIT ?",
                        (last, *params, min(_FIND_BATCH, MOST_NODES_SCANNED - scanned)),
                    )
                ).fetchall()
                if not nodes:
                    break
                keys = [node["key"] for node in nodes]
                holders = await (
                    await db.execute(
                        "SELECT o.key, p.id AS project_id, p.name, p.catalog_item_id,"
                        f" MAX(v.id) AS version_id FROM node_owners o{readable}"
                        f" WHERE o.key IN ({','.join('?' * len(keys))})"
                        " GROUP BY o.key, p.id",
                        (*params, *keys),
                    )
                ).fetchall()
                sources: dict[str, list[ItemSource]] = {}
                for r in holders:
                    sources.setdefault(r["key"], []).append(
                        ItemSource(
                            r["project_id"], r["name"], r["catalog_item_id"], r["version_id"]
                        )
                    )
                batch = [
                    Candidate(n["key"], n["kind"], n["interface_json"], tuple(sources[n["key"]]))
                    for n in nodes
                    if n["key"] in sources
                ]
                found.extend(await asyncio.to_thread(answers, batch, interface, text))
                scanned += len(nodes)
                last = keys[-1]
                if len(found) > limit:
                    return ItemsFound(tuple(found[:limit]), more=True, after=found[limit - 1].key)
            else:
                return ItemsFound(tuple(found), more=True, after=last)
        return ItemsFound(tuple(found), more=False, after=None)

    async def node_holders(self, key: str) -> list[str]:
        async with self._connect() as db:
            rows = await (
                await db.execute(
                    "SELECT owner FROM node_owners WHERE key = ? ORDER BY owner", (key,)
                )
            ).fetchall()
        return [r["owner"] for r in rows]

    async def forget_node(
        self,
        key: str,
        *,
        then: Callable[[], Awaitable[object]] | None = None,
        unless_held: bool = False,
        unused_since: str | None = None,
    ) -> bool:
        """Remove the rows of ``key``: the node, its files, its holders and its members,
        and the root ``key`` was of any version.

        ``then`` is awaited once the rows are removed and before that is
        committed, in the one write transaction, so where it raises nothing is
        removed. Returns whether there was a node. Raises :class:`NodeInUse`,
        with nothing removed and ``then`` not run, where ``key`` is a member of
        another node: an item cannot lose a member it is keyed by. Checked in
        that same transaction, so no member is added between the check and the
        removal. ``unless_held`` lets go of a node nothing needs rather than
        recalling one: a node anyone holds, or another node is keyed by, is
        kept, nothing removed, ``then`` not run and ``False`` returned, with no
        :class:`NodeInUse`; asked in that transaction too, so no holder or
        member is added between.

        ``unused_since`` keeps a node used at that time or later in the same
        way: ``False``, nothing removed and ``then`` not run, so a put that
        finds or stores the node after it was listed for removal keeps it.

        The connection, and with it the write lock, is held until ``then``
        returns, cancelled or not; ``then`` therefore returns only once it no
        longer acts, waiting out any thread it runs.
        """
        # Uncommitted when the connection closes on a raise, so rolled back.
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            if unless_held:
                needed = (
                    "SELECT 1 FROM node_owners WHERE key = ?"
                    " UNION ALL SELECT 1 FROM node_members WHERE child_key = ? LIMIT 1"
                )
                if await (await db.execute(needed, (key, key))).fetchone() is not None:
                    return False
            if unused_since is not None:
                used = await (
                    await db.execute(
                        "SELECT COALESCE(used_at, created_at) AS used_at FROM nodes WHERE key = ?",
                        (key,),
                    )
                ).fetchone()
                if used is not None and used["used_at"] >= unused_since:
                    return False
            await _refuse_a_member(db, key)
            cursor = await db.execute("DELETE FROM nodes WHERE key = ?", (key,))
            # A version whose root this was has no tree to read any more: it is
            # read, re-run and edited as one that never recorded one.
            await db.execute(
                "UPDATE script_versions SET root_key = NULL WHERE root_key = ?", (key,)
            )
            if then is not None:
                await then()
            await db.commit()
        return cursor.rowcount > 0

    async def replace_solid_node(
        self,
        key: str,
        *,
        doc: Mapping[str, Any],
        recipe: str,
        params: Mapping[str, Any],
        then: Callable[[], Awaitable[Sequence[Blob]]],
    ) -> None:
        """Replace the files of the solid ``key`` by awaiting ``then``, and record them.

        In one write transaction: ``key`` is first found a member of no other
        node, then ``then`` replaces the files and returns their blob rows, which
        are recorded as :meth:`record_solid_node` records them, and only then is
        it committed. So no member is added between the check and the
        replacement, and the rows change with the files. Raises
        :class:`NodeInUse`, with ``then`` not run, where ``key`` is a member: an
        item is keyed by its members' solids, so one is never changed under it.

        The transaction holds the database's write lock, so ``then`` is to do no
        more than the swap itself. The connection, and the lock, is held until
        ``then`` returns, cancelled or not; ``then`` therefore returns only once
        it no longer acts, waiting out any thread it runs.
        """
        async with self._connect() as db:
            await db.execute("BEGIN IMMEDIATE")
            await _refuse_a_member(db, key)
            blobs = await then()
            await _write_solid_rows(db, key, doc=doc, recipe=recipe, params=params, blobs=blobs)
            await db.commit()

    # ---- housekeeping ---------------------------------------
    async def sweep_orphans(
        self,
        *,
        dry_run: bool = False,
        grace_days: float = DEFAULT_SWEEP_GRACE_DAYS,
        keep_names: tuple[str, ...] = (),
    ) -> list[str]:
        """Delete artifact blob files with no referencing row.

        Only files older than ``grace_days`` are eligible. The default is not
        zero, and that is a safety property rather than a preference: the
        generation, chat and reparametrize paths stage their exports *inside*
        this tree, with no row, for the whole of a run. Swept, the run finishes
        with a version that has no artifacts and reports no error, because the
        producers guard the copy with ``if src and Path(src).exists()``. A
        caller that names no grace must not be able to do that.

        ``keep_names`` are filenames a live version holds without a row — a
        sliced print job is one, read back by the routes that send or download
        it. They are kept only while something referenced sits beside them, so
        the protection is "belongs to a version that still exists" rather than
        "is called this", and a deleted version's leftovers are still reported.

        With ``dry_run`` the orphans are listed but not deleted. Empty version
        dirs are removed after a real sweep.
        """
        referenced = {_file_key(p) for p in await self.all_artifact_paths()}
        # Directories that still hold something referenced. What a live version
        # keeps without a row sits in one of these; a dead version's does not.
        live_dirs = {str(Path(p).parent) for p in referenced}
        cutoff = time.time() - grace_days * 86400
        orphans: list[str] = []
        keep = frozenset(keep_names)  # a bare str here would match by substring
        if not self.artifacts_dir.exists():
            return orphans

        # The walk is thousands of `stat` calls and belongs off the event loop,
        # the way `catalog/loader.py` pushes its own filesystem work across.
        orphans, matched, seen = await asyncio.to_thread(
            _scan, self.artifacts_dir, referenced, live_dirs, keep, cutoff
        )

        if referenced and seen and not matched:
            # Every row points somewhere this walk did not go. Read literally
            # that says the whole tree is litter, which is never what it means:
            # it means the rows and the walk disagree about how to spell a path
            # — a database written under one working directory and opened under
            # another, most likely. Answering "all of it" to a question about
            # what is safe to delete is the one answer that must never be a
            # guess, so this refuses instead.
            raise ReferencesUnrecognisable(
                f"{len(referenced)} artifact row(s) on record and {seen} file(s) on disk, "
                "and none of them are the same file. Refusing to call any of it unreferenced."
            )

        if not dry_run:
            for path in orphans:
                with contextlib.suppress(OSError):
                    Path(path).unlink()
        if not dry_run:
            for d in sorted((p for p in self.artifacts_dir.rglob("*") if p.is_dir()), reverse=True):
                try:
                    d.rmdir()
                except OSError:
                    pass  # not empty
        return orphans


class _ConfiguredConnection:
    """Async context manager that opens a connection with row+FK setup."""

    def __init__(self, conn):
        self._conn = conn

    async def __aenter__(self):
        db = await self._conn
        try:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            # Cut short here, by a cancellation above all, nothing reaches
            # __aexit__; and a cancelled task kept with its result unread keeps
            # this connection referenced, so its thread, which is no daemon,
            # would hold the process open at exit.
            await db.close()
            raise
        self._db = db
        return db

    async def __aexit__(self, *exc):
        await self._db.close()


def _written_interface(interface: Mapping[str, Any]) -> str:
    """``interface`` as an interface is recorded: read as the schema-2 item's, envelope
    sizes above zero, in at most :data:`MOST_INTERFACE_BYTES`; ``ValueError`` otherwise."""
    try:
        checked = Interface.model_validate_json(json.dumps(interface))
    except ValidationError as refused:
        raise ValueError(f"not an item interface: {refused}") from refused
    if checked.envelope is not None and min(checked.envelope) <= 0:
        raise ValueError("an interface's envelope sizes are above zero")
    written = checked.model_dump_json()
    if len(written.encode()) > MOST_INTERFACE_BYTES:
        raise ValueError(f"an interface is written in at most {MOST_INTERFACE_BYTES} bytes")
    return written


async def _write_solid_rows(
    db: aiosqlite.Connection,
    key: str,
    *,
    doc: Mapping[str, Any],
    recipe: str,
    params: Mapping[str, Any],
    blobs: Sequence[Blob],
) -> None:
    """Write the node of the solid ``key``, unless it is there, and make its blob rows ``blobs``."""
    await db.execute(
        "INSERT OR IGNORE INTO nodes (key, kind, doc_json, recipe, params_json, created_at)"
        " VALUES (?, 'solid', ?, ?, ?, ?)",
        (key, json.dumps(doc, sort_keys=True), recipe, json.dumps(params), _now()),
    )
    # Stored now, or found stored by a put that would have stored it: used either way.
    await db.execute("UPDATE nodes SET used_at = ? WHERE key = ?", (_now(), key))
    await db.execute("DELETE FROM blobs WHERE key = ?", (key,))
    await db.executemany(
        "INSERT INTO blobs (key, kind, lod, path, bytes, sha256) VALUES (?, ?, ?, ?, ?, ?)",
        [(key, b.kind, b.lod, b.path, b.bytes, b.sha256) for b in blobs],
    )


async def _record_tree(db: aiosqlite.Connection, version_id: int, tree: Rekeyed) -> None:
    """Write ``tree`` as the tree the version ``version_id`` is, in ``db``'s open transaction.

    Raises :class:`LookupError` where a leaf or kept node of it is gone.
    """
    for key in dict.fromkeys((*tree.leaves, *tree.kept)):
        if await (await db.execute("SELECT 1 FROM nodes WHERE key = ?", (key,))).fetchone() is None:
            raise LookupError(f"the node {key} of the tree is gone")
    now = _now()
    await db.executemany(
        "INSERT OR IGNORE INTO nodes (key, kind, doc_json, created_at, used_at)"
        " VALUES (?, 'members', ?, ?, ?)",
        [(key, json.dumps(doc, sort_keys=True), now, now) for key, doc in tree.documents],
    )
    await db.executemany(
        "INSERT OR IGNORE INTO node_members (parent_key, name, child_key, placement_json)"
        " VALUES (?, ?, ?, ?)",
        [(parent, name, child, json.dumps(list(pose))) for parent, name, child, pose in tree.rows],
    )
    holder = f"{_VERSION_HOLDER}{version_id}"
    await db.executemany(
        "INSERT OR IGNORE INTO node_owners (key, owner) VALUES (?, ?)",
        [(key, holder) for key in (*tree.leaves, *tree.kept, *(key for key, _ in tree.documents))],
    )
    # Imported here: the tree's module reaches this one through the closure.
    from cadless.node_tree import tree_steps  # noqa: PLC0415

    steps = tree_steps(tree.root)
    await db.execute(
        "UPDATE script_versions SET root_key = ?, steps_json = ? WHERE id = ?",
        (tree.key, json.dumps(steps) if steps else None, version_id),
    )


async def _version_and_nodes_there(
    db: aiosqlite.Connection, version_id: int, keys: Sequence[str]
) -> bool:
    """Whether the version ``version_id`` and a node under each of ``keys`` are all there."""
    version = await (
        await db.execute("SELECT 1 FROM script_versions WHERE id = ?", (version_id,))
    ).fetchone()
    if version is None:
        return False
    for key in dict.fromkeys(keys):
        if await (await db.execute("SELECT 1 FROM nodes WHERE key = ?", (key,))).fetchone() is None:
            return False
    return True


async def _refuse_a_member(db: aiosqlite.Connection, key: str) -> None:
    """Raise :class:`NodeInUse` where ``key`` is a member of another node."""
    rows = await (
        await db.execute(
            "SELECT DISTINCT parent_key FROM node_members WHERE child_key = ? ORDER BY parent_key",
            (key,),
        )
    ).fetchall()
    if rows:
        raise NodeInUse(key, [r["parent_key"] for r in rows])


def _project(r) -> Project:
    return Project(
        r["id"],
        r["name"],
        r["created_at"],
        r["updated_at"],
        r["current_version_id"],
        r["branched_from_version_id"],
        r["derived_from_project_id"],
        r["catalog_item_id"],
        # Falls back rather than trusting the column, because a row read through
        # a connection older than the migration would otherwise put None into a
        # field typed str and fail somewhere further away than here.
        r["owner"] or LOCAL.key,
    )


def _plugin_record(stored: object) -> dict | None:
    """One plugin record out of the database, or nothing when it is not one.

    A build writes this and the same build reads it back, so a bad value here
    means that build wrote something it could not have meant — but this is still
    the boundary where a project listing would otherwise fail whole over one
    row, and the caller cannot tell a corrupt record from a missing one anyway.
    Both answer ``None``.
    """
    if not isinstance(stored, str):
        return None
    try:
        loaded = json.loads(stored)
    except json.JSONDecodeError:
        logger.warning("a plugin record could not be read back and was answered as absent")
        return None
    return loaded if isinstance(loaded, dict) else None


async def _carry_publish_forward(db) -> None:
    """Move the old publish columns into the per-plugin table, once and for all.

    Runs on every ``init()`` while the columns still exist, so it has to be
    idempotent and it has to lose to a later write: `INSERT ... ON CONFLICT DO
    NOTHING` leaves alone any project a build has since recorded against itself.
    Without that, every restart would drop the current record back to whatever
    the columns held before this change.

    A row whose meta cannot be read still carries its address forward. The
    address is the part that cannot be recovered by asking anywhere else, and
    dropping the whole record because the smaller half is unreadable would lose
    the larger one for no gain.

    ``updated_at`` is the project's, not the publish's — the old schema never
    recorded when a publish happened, so there is no better value and this one
    must not be read as one. It also means the one case this does lose cannot be
    resolved by comparison afterwards: a publish made by *older* code after an
    upgrade, then upgraded again, keeps the newer plugin row and drops the
    columns' newer values. That is the accepted cost of losing to a later write,
    and a downgrade is not a path this supports.
    """
    carried = await (
        await db.execute(
            "SELECT id, published_slug, publish_meta_json, updated_at FROM projects"
            " WHERE published_slug IS NOT NULL"
        )
    ).fetchall()
    for row in carried:
        record: dict[str, Any] = {"slug": row["published_slug"]}
        meta = _plugin_record(row["publish_meta_json"])
        if meta is not None:
            record["meta"] = meta
        await db.execute(
            "INSERT INTO project_plugin_data(project_id, plugin, data_json, updated_at)"
            " VALUES (?,?,?,?) ON CONFLICT(project_id, plugin) DO NOTHING",
            (row["id"], LEGACY_PUBLISH_PLUGIN, json.dumps(record), row["updated_at"]),
        )


#: A lineage that cannot be followed to its end: a row it names is gone, or it
#: comes back on itself.
_BROKEN = object()


def _lineage_root(
    project_id: int,
    projects: Mapping[int, Any],
    version_project: Mapping[int, int],
    known: dict[int, Any] | None = None,
):
    """Where ``project_id``'s copies and branches lead: a catalog id, ``None`` or :data:`_BROKEN`.

    ``None`` is a person's own project at the end of the line, whose files are
    the engine's own builds. Walked to the end, so a copy of a copy answers for
    the item at the bottom of the line.

    ``known`` holds what earlier walks found, by project, and is given every
    project this walk passes: each leads where the walk does, so a line of
    copies is walked once rather than again from each of them.
    """
    known = {} if known is None else known
    # In the order passed, to fill ``known``, and asked of at every step: a dict.
    seen: dict[int, None] = {}
    current: int | None = project_id
    while True:
        if current in known:
            found = known[current]
            break
        if current is None or current in seen or current not in projects:
            found = _BROKEN
            break
        seen[current] = None
        project = projects[current]
        if project["catalog_item_id"] is not None:
            found = project["catalog_item_id"]
            break
        if project["derived_from_project_id"] is not None:
            current = project["derived_from_project_id"]
        elif project["branched_from_version_id"] is not None:
            current = version_project.get(project["branched_from_version_id"])
        else:
            found = None
            break
    for passed in seen:
        known[passed] = found
    return found


def _made_by_copying(versions, projects: Mapping[int, Any], seeds: Mapping[int, int]) -> set[int]:
    """Which of ``versions`` a copy or a branch wrote, rather than a build since.

    A copy keeps the times of the versions it copies, which are older than the
    copy; one made before it kept them wrote every version as new, so then all
    of the project's count. A branch writes one version, its first.
    """
    made: set[int] = set()
    by_project: dict[int, list] = {}
    for r in versions:
        by_project.setdefault(r["project_id"], []).append(r)
    for project_id, rows in by_project.items():
        project = projects.get(project_id)
        if project is None:
            continue
        if project["derived_from_project_id"] is not None:
            older = {r["id"] for r in rows if r["created_at"] < project["created_at"]}
            made |= older or {r["id"] for r in rows}
        elif project["branched_from_version_id"] is not None:
            made |= {r["id"] for r in rows if r["id"] == seeds.get(project_id)}
    return made


def _version(r) -> ScriptVersion:
    bbox = tuple(json.loads(r["bbox_json"])) if r["bbox_json"] else None
    params = json.loads(r["parameters_json"]) if r["parameters_json"] else {}
    return ScriptVersion(
        r["id"],
        r["project_id"],
        r["prompt"],
        r["code"],
        bool(r["ok"]),
        r["error"],
        r["volume"],
        bbox,
        r["created_at"],
        params,
        r["parent_version_id"],
        r["candidate_of_version_id"],
        r["plan_step"],
        bool(r["built_as_assembly"]),
        parts_record(json.loads(r["parts_json"])) if r["parts_json"] else None,
        r["root_key"],
        None if r["unverified_copy"] is None else bool(r["unverified_copy"]),
        r["export_scale"],
        bool(r["from_tree"]),
    )


def _artifact(r) -> Artifact:
    return Artifact(r["id"], r["version_id"], r["kind"], r["path"], r["bytes"], r["part"])


def _session(r) -> ChatSession:
    return ChatSession(r["id"], r["project_id"], r["created_at"], r["updated_at"])


def _message(r) -> ChatMessage:
    return ChatMessage(
        r["id"],
        r["session_id"],
        r["seq"],
        r["role"],
        r["content"],
        r["status"],
        r["error"],
        r["version_id"],
        r["created_at"],
        _blocks_from_json(r["blocks_json"]),
    )


def _kb_entry(r) -> KBEntry:
    params = json.loads(r["params_json"]) if r["params_json"] else {}
    signature = json.loads(r["signature_json"]) if r["signature_json"] else {}
    provenance = json.loads(r["provenance_json"]) if r["provenance_json"] else {}
    embedding = json.loads(r["embedding_json"])
    return KBEntry(
        r["id"],
        r["nl_intent"],
        r["code"],
        embedding,
        r["created_at"],
        params,
        signature,
        provenance,
        r["owner"] or LOCAL.key,
    )


_default_store: Store | None = None


def get_store() -> Store:
    """Process-wide Store built from settings (used by the API layer)."""
    global _default_store
    if _default_store is None:
        _default_store = Store()
    return _default_store


def _part_at(doc: Mapping[str, Any]) -> tuple[int, tuple[float, ...]] | None:
    """Where a part node's whole build first places it, as its document records it,
    or ``None`` where it records none or not as a place and twelve finite numbers."""
    place, location = doc.get("place"), doc.get("location")
    try:
        if (
            doc.get("part") is None
            or type(place) is not int
            or place < 0
            or not isinstance(location, list)
            or len(location) != 12
            or not all(type(v) in (int, float) and math.isfinite(v) for v in location)
        ):
            return None
    except OverflowError:  # an integer too large for a float: no number to place by
        return None
    return place, tuple(float(v) for v in location)
