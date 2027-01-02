"""Tell whether a project is catalog-derived (read-only) —.

Catalog items are loaded as ordinary projects and marked with the catalog item
they came from, on the project row (``projects.catalog_item_id``). Catalog items
are *read-only*: their parameters can be viewed but not edited; a user customizes
a catalog item by cloning it first, and the clone carries no mark, so it is
editable. The helpers here read that mark so the API can flag catalog projects
and refuse mutations on them.

The mark used to live in the sidecar ledger beside the store db, which every
mutating route had to open and parse per request. One unreadable copy of that file
therefore took the project list, chat, generate, rerun and revert down with it —
none of which are about catalog items — and answering "no catalog items" instead
would have made every one of them editable. Asking the db costs a
query the response is usually making anyway, and cannot half-fail. What is left
in the ledger is what the catalog pages *display*, and the domain that says which
unit an item's scripts are written in; see ``cadless.catalog.ledger``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from fastapi import HTTPException

from cadless.catalog.domains import MM_PER_UNIT, find_domain
from cadless.catalog.holders import SHARED, holder_for, holder_roots
from cadless.catalog.importer import preview_items
from cadless.catalog.ledger import Ledger, LedgerUnreadable
from cadless.scoped_store import ScopedStore
from cadless.store import Project, ScriptVersion, Store

logger = logging.getLogger(__name__)


def ledger_for(store: ScopedStore | Store) -> Ledger:
    """The shared catalog's ledger, which sits beside the active store's database;
    each principal's sits beside it (:meth:`Ledger.for_holder`)."""
    return Ledger(Path(store.db_path).parent / "catalog-ledger.json")


def caller_holder(store: ScopedStore) -> str:
    """The holder of the received catalogue ``store``'s caller places into and
    changes: the caller's own, or the shared one for this machine's own user."""
    return holder_for(store.principal.key)


def _holders_read_by(store: ScopedStore | Store) -> list[str]:
    """The holders whose catalogue ``store`` reads: the shared one and its
    caller's own, or every holder through the unscoped store."""
    if isinstance(store, ScopedStore):
        return list(dict.fromkeys((SHARED, caller_holder(store))))
    return [holder for holder, _ in holder_roots()]


@dataclass(frozen=True)
class CatalogDetails:
    """The catalog ledgers' entries, each holder's apart.

    Apart because an id is not one item: a principal can hold an item of an id
    the shared catalogue holds too, each with its own details, and which is
    meant is told by whose the project is.
    """

    held: Mapping[str, Mapping[str, dict]]

    def of(self, item: Project) -> dict | None:
        """The details of the catalog item ``item`` is, from its holder's ledger."""
        if item.catalog_item_id is None:
            return None
        entry = self.held.get(holder_for(item.owner), {}).get(item.catalog_item_id)
        return entry if isinstance(entry, dict) else None

    def names_any(self) -> bool:
        """Whether any ledger read names an item."""
        return any(self.held.values())


async def catalog_metadata(store: ScopedStore | Store) -> CatalogDetails:
    """The display metadata of the catalogs ``store`` reads, read off the event loop.

    The catalog pages need this, and so does :func:`authoring_units` for a
    project descending from a catalog item. Routes deciding whether a project is
    read-only must not call it — that is what put a JSON parse on the path of
    every write. Raises ``LedgerUnreadable`` if a ledger it reads is damaged;
    its callers degrade to what the db knows rather than failing the request.
    """
    ledger = ledger_for(store)

    def read() -> CatalogDetails:
        return CatalogDetails(
            {holder: ledger.for_holder(holder).entries() for holder in _holders_read_by(store)}
        )

    return await asyncio.to_thread(read)


async def read_catalog(store: ScopedStore | Store) -> CatalogDetails | None:
    """The catalog ledgers' entries, or ``None``, logged, where one cannot be read."""
    try:
        return await catalog_metadata(store)
    except (LedgerUnreadable, OSError, ValueError):
        # ValueError: bytes that are not text fail before the JSON parse that
        # turns a bad file into LedgerUnreadable.
        logger.warning("the catalog ledger cannot be read", exc_info=True)
        return None


async def _line_end(store: ScopedStore | Store, project: Project) -> Project | None:
    """The project ``project``'s line ends at: the catalog item it was copied or
    branched from, however many times over, or the one nothing was copied or
    branched from. ``None`` where the line breaks or loops."""
    seen: set[int] = set()
    while project.catalog_item_id is None:
        if project.id in seen:
            return None
        seen.add(project.id)
        source_id = project.derived_from_project_id
        if source_id is None and project.branched_from_version_id is not None:
            origin = await store.get_version(project.branched_from_version_id)
            if origin is None:
                return None
            source_id = origin.project_id
        if source_id is None:
            return project
        source = await store.get_project(source_id)
        if source is None:
            return None
        project = source
    return project


async def holds_its_items_code(
    store: ScopedStore | Store, project: Project, version: ScriptVersion
) -> bool:
    """Whether ``version``, in ``project``, holds the code of one of the versions of
    the catalog item ``project``'s line goes back to.

    What a mark leaves open: it says a version's files may be a package's, not
    that its code is its item's; the code is what says which marked versions
    are. False also where the line breaks, loops or reaches no item, where it
    cannot be told.
    """
    end = await _line_end(store, project)
    if end is None or end.catalog_item_id is None:
        return False
    return any(v.code == version.code for v in await store.list_versions(end.id))


async def authoring_units(
    store: ScopedStore | Store, project: Project, *, catalog: CatalogDetails | None = None
) -> str | None:
    """The unit ``project``'s scripts are written in, or ``None`` where it cannot be read.

    A project nothing was copied or branched from was written by the engine, in
    millimetres. One that was takes the unit of the catalog item its line goes back
    to: its versions keep the size the catalog filed in millimetres, while a build
    of the same script measures it in the script's own unit, so for an item written
    in metres the two are a thousand times apart. Only a project descending from a
    catalog item reads the ledger, and a ledger that cannot answer -- damaged, or no
    longer holding the item -- answers ``None`` rather than failing the request
    that asked: an unreadable ledger once took every write route down with it.

    What is read as millimetres without being shown to be is a project whose
    origin was never written: a copy made before the database recorded where
    copies come from, or a branch whose writes stopped between its seed and its
    origin while the origin was still written last. With no pointer to follow,
    each looks like a project nothing was copied from.

    ``catalog`` is the ledger's entries where the caller has read them already.
    """
    end = await _line_end(store, project)
    if end is None:
        return None
    if end.catalog_item_id is None:
        return "mm"
    entries = catalog if catalog is not None else await read_catalog(store)
    if entries is None:
        return None
    entry = entries.of(end)
    key = entry.get("domain") if entry is not None else None
    domain = find_domain(key) if isinstance(key, str) else None
    return domain.authoring_units if domain is not None else None


def scale_unread(outcome: str) -> str:
    """The refusal of a build from code whose scale is not told, with ``outcome``,
    what was therefore not done, and what to do instead."""
    return (
        "This version's script cannot be built again: the unit it is written in "
        "cannot be worked out from the catalog item, the version it came from or "
        f"its own files. {outcome} Describe the model in the chat to build a new one."
    )


async def built_scale(
    store: ScopedStore | Store,
    project: Project,
    version: ScriptVersion,
    *,
    catalog: CatalogDetails | None = None,
) -> float | None:
    """The scale a build of ``version``'s script is made at, script unit to
    millimetres: the scale its files were exported at, unless an earlier release
    rewrote a copied version's at 1.0.

    As recorded where it was, and only as one of the units' scales: any other would
    build the model that many times over. Before it was recorded, every build the
    engine made was exported at 1.0, and the loader filed a catalog item's own
    versions at its domain's scale; a copy or a branch can hold either. A copy keeps
    the time of each version it copies, so a copied version is followed back to the
    one row of its source with that time, until the catalog item, whose steps are at
    its unit's scale, or the project the version was built in. A branch's seed --
    its first version, holding the code of the one it was branched from -- is
    followed back to that one. ``None`` where that cannot be told: the item's unit
    cannot be read, a copy kept no times, or the row a version was copied or
    branched from is gone or not the only one of its time. ``catalog`` is as
    :func:`authoring_units` takes it.
    """
    if (
        version.export_scale is None
        and await authoring_units(store, project, catalog=catalog) == "mm"
    ):
        return 1.0
    seen: set[int] = set()
    while version.export_scale is None:
        if version.id in seen:
            return None
        seen.add(version.id)
        if project.catalog_item_id is not None:
            units = await authoring_units(store, project, catalog=catalog)
            return None if units is None else MM_PER_UNIT.get(units)
        versions = await store.list_versions(project.id)
        if project.derived_from_project_id is not None:
            # The versions a copy copied are older than it; one with none older
            # kept no times, and cannot say which of its versions it wrote.
            if not any(v.created_at < project.created_at for v in versions):
                return None
            if version.created_at >= project.created_at:
                return 1.0
            source = await store.get_project(project.derived_from_project_id)
            same = (
                []
                if source is None
                else [
                    v
                    for v in await store.list_versions(source.id)
                    if v.created_at == version.created_at
                ]
            )
            if len(same) != 1:
                return None
            project, version = source, same[0]
            continue
        seed = min((v.id for v in versions), default=None)
        if project.branched_from_version_id is None or version.id != seed:
            return 1.0
        source_version = await store.get_version(project.branched_from_version_id)
        origin = (
            await store.get_project(source_version.project_id)
            if source_version is not None
            else None
        )
        if source_version is None or origin is None:
            return None
        if version.code != source_version.code:
            # A branch stopped before its seed was written has none: its first
            # version is a model built in it, as any other there is.
            return 1.0
        project, version = origin, source_version
    return version.export_scale if version.export_scale in MM_PER_UNIT.values() else None


async def settle_scales(store: ScopedStore | Store, projects: Iterable[Project]) -> int:
    """Record the scale :func:`built_scale` tells for each version of ``projects``
    that has none recorded, while the line it follows is still there: a version
    copied or branched before scales were recorded is told by the row it came from,
    and once that row is deleted the line no longer tells it. Returns how many were
    recorded; one whose scale cannot be told is left unrecorded.

    Nothing is recorded where the ledger cannot be read, or where neither it nor
    the database names any item, since a record is never replaced: a line reaching
    a catalog item would read as no unit, and on a database that names its items
    in the ledger alone, as millimetres until a start marks them on their rows.
    The ledger is read once, and what is found is written in one go.

    For a copy an earlier rerun rewrote at 1.0 this is its line's scale rather than
    the one its files are at.
    """
    catalog = await read_catalog(store)
    if catalog is None or not (catalog.names_any() or await store.catalog_item_ids()):
        return 0
    scales: dict[int, float] = {}
    for project in projects:
        for version in await store.list_versions(project.id):
            if version.export_scale is not None:
                continue
            scale = await built_scale(store, project, version, catalog=catalog)
            if scale is not None:
                scales[version.id] = scale
    return await store.set_version_scales(scales)


async def is_catalog_project(store: ScopedStore, project_id: int) -> bool:
    """True if ``project_id`` is a catalog item (and therefore read-only)."""
    project = await store.get_project(project_id)
    return project is not None and project.catalog_item_id is not None


async def reject_if_catalog(
    store: ScopedStore, project_id: int, action: str, *, remedy: str | None = None
) -> None:
    """Refuse a mutation on a catalog item with the shared read-only 403.

    Every route that mutates a catalog item goes through here, so the refusal
    reads the same wherever a user meets it. ``action`` completes "Clone the item
    to ..." with what was being attempted.

    ``remedy`` replaces that second sentence and makes ``action`` unused. Cloning
    answers most of these — you get an editable copy of what you were denied —
    but it does not answer deletion: a copy is not a way to remove the original.
    """
    if await is_catalog_project(store, project_id):
        advice = remedy or f"Clone the item to {action}."
        raise HTTPException(
            status_code=403,
            detail=f"Catalog items are read-only. {advice}",
        )


#: What a preview is refused, and what ends it. One sentence wherever a person
#: meets one, so the remedy reads the same on every route.
PREVIEW_REFUSAL = (
    "This item's files could not be shown to be ones this engine rebuilt, so it is "
    "shown only as an unverified preview and cannot be {action}. An item imported "
    "by an earlier release is rebuilt by removing it and importing its package again."
)


async def is_preview(store: ScopedStore, project_id: int) -> bool:
    """Whether ``project_id`` is a catalog item shown only as an unverified preview.

    A project with no catalog mark is the person's own and never one: its files
    are what the engine built for them.
    """
    project = await store.get_project(project_id)
    if project is None or project.catalog_item_id is None:
        return False
    holder = holder_for(project.owner)
    return bool(
        await asyncio.to_thread(partial(preview_items, [project.catalog_item_id], holder=holder))
    )


#: What a version marked as a copy is refused, and what ends it. "May": a version
#: whose lineage broke, or that nothing has settled yet, is marked without being
#: shown to be a copy. Not the item's remedy: removing the item would leave the
#: copy as it is.
COPY_REFUSAL = (
    "This version may hold files an earlier release copied from an item this engine "
    "did not rebuild, so it is shown only as an unverified preview and cannot be "
    "{action}. Running it again, while it can still be traced to the catalog item "
    "it came from, makes its files this engine's own; building it again makes a new "
    "version that is."
)


def is_unverified_copy(version: ScriptVersion) -> bool:
    """Whether ``version`` holds files copied from an item no rebuild vouches for.

    One not yet settled counts: until something has looked, nothing says its
    files are the engine's.
    """
    return version.unverified_copy is not False


async def is_unverified(store: ScopedStore, version: ScriptVersion) -> bool:
    """Whether ``version`` is shown only as an unverified preview, as an item or a copy."""
    return is_unverified_copy(version) or await is_preview(store, version.project_id)


async def is_preview_version(store: ScopedStore, version_id: int) -> bool:
    """Whether ``version_id`` is shown only as a preview. An unknown version is not one."""
    version = await store.get_version(version_id)
    return version is not None and await is_unverified(store, version)


async def preview_refusal(store: ScopedStore, version_id: int, action: str) -> str | None:
    """Why ``version_id`` cannot be ``action``, as a preview; ``None`` when it is not one.

    A copy is told its own remedy, which differs from an item's.
    """
    version = await store.get_version(version_id)
    if version is None:
        return None
    if is_unverified_copy(version):
        return COPY_REFUSAL.format(action=action)
    if await is_preview(store, version.project_id):
        return PREVIEW_REFUSAL.format(action=action)
    return None


async def reject_if_preview(store: ScopedStore, project_id: int, action: str) -> None:
    """Refuse ``action`` on a preview with the shared 409."""
    if await is_preview(store, project_id):
        raise HTTPException(status_code=409, detail=PREVIEW_REFUSAL.format(action=action))
