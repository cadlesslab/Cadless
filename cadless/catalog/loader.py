"""Load / clear catalog houses into the backend Store (Phase 1).

A house is loaded by creating a project, adding one version per ladder step
(chaining ``parent_version_id``), copying each step's pre-rendered artifacts into
the store and registering them, replaying the instructions into the chat session,
and pointing the project's current version at the final step. The sidecar ledger
records the mapping so ``load`` is idempotent and ``clear`` is precise.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from cadless import exporters
from cadless.artifact_kinds import SOLID_KINDS, solid_file
from cadless.assembly_motion import MOTION_FILE, MOTION_KIND
from cadless.catalog import aside as aside_module
from cadless.catalog.catalog_node import CatalogNode, item_node, ladder_node
from cadless.catalog.confined import flatten
from cadless.catalog.domains import get_domain
from cadless.catalog.flatten import MOST_LOAD_SECONDS, FlattenRefused
from cadless.catalog.holders import (
    SHARED,
    claim_root,
    holder_for,
    holder_of,
    holder_roots,
    is_received,
    received_root,
)
from cadless.catalog.importer import (
    INSTALLED_BY,
    CatalogImportUnavailable,
    discard_item_dir,
    imported_item_dir,
    installer_of,
    received_items_of,
    stored_closure,
    stored_roots_named,
)
from cadless.catalog.ledger import Ledger, LedgerBusy, LedgerUnreadable
from cadless.catalog.manifest import (
    PART_KEY_SEPARATOR as PART_KEY_SEPARATOR,  # what a reader of baked items asks this loader
)
from cadless.catalog.manifest import (
    CatalogManifest,
    CatalogStep,
    discover_houses,
    load_manifest,
    openable,
    read_source_json,
    step_artifact_path,
    step_code_path,
    thumbnail_path,
)
from cadless.held_files import copy_new, held_dir
from cadless.params import extract_params, unrecordable
from cadless.scoped_store import AnyStore, BuildStore, catalogue_view, system_view
from cadless.store import Store

logger = logging.getLogger(__name__)

# The name a build gives each file it writes once for the whole of it, by kind.
_WHOLE_BUILD_NAMES = {**exporters.ASSEMBLY_FILES, MOTION_KIND: MOTION_FILE}


def item_content_hash(house_dir: Path, manifest: CatalogManifest | None = None) -> str:
    """Content hash of an item's manifest + step code + provenance (#23).

    The manifest embeds baked geometry/artifact/thumbnail state, so any re-bake
    or re-author changes this hash even when the step code is untouched;
    ``source.json`` is included so a provenance-only correction also counts as
    a change. Pass an already-loaded ``manifest`` to skip re-parsing it.

    An item authored in another unit than the millimetre is filed with its
    sizes converted (``_mm_per_unit``), and the factor is hashed too, so the
    hash an engine that filed them unconverted recorded no longer matches and
    the item's rows are converted in place (``load_house``). A millimetre item's
    hash is what it always was.
    """
    house_dir = Path(house_dir)
    manifest = manifest or openable(load_manifest(house_dir))
    mm_per_unit = _mm_per_unit(manifest)
    conversion = b""
    if mm_per_unit != 1.0:
        conversion = f"geometry recorded in millimetres, x{mm_per_unit!r}".encode()
    return _content_hash(house_dir, manifest, conversion)


def _hash_before_conversion(house_dir: Path, manifest: CatalogManifest) -> str:
    """The content hash an engine that filed an item's sizes unconverted recorded."""
    return _content_hash(Path(house_dir), manifest)


def _content_hash(house_dir: Path, manifest: CatalogManifest, extra: bytes = b"") -> str:
    item = house_dir.resolve()
    digest = hashlib.sha256()
    digest.update((house_dir / "manifest.json").read_bytes())
    for step in manifest.steps:
        digest.update(step_code_path(item, step).read_bytes())
    source_path = house_dir / "source.json"
    if source_path.exists():
        digest.update(source_path.read_bytes())
    digest.update(extra)
    return "sha256:" + digest.hexdigest()


def _mm_per_unit(manifest: CatalogManifest) -> float:
    """Millimetres in one of the units the item is authored in: its domain's.

    A step records its size and volume in those units; a version's are filed in
    millimetres.
    """
    return get_domain(manifest.domain).export_scale


def _filed_geometry(manifest: CatalogManifest) -> list[tuple[float | None, tuple | None]]:
    """Each step's ``(volume, bbox)`` as a version files it: in millimetres."""
    mm_per_unit = _mm_per_unit(manifest)
    filed = [step.geometry.in_millimetres(mm_per_unit) for step in manifest.steps]
    return [(geometry.volume, geometry.bbox) for geometry in filed]


def _copy_artifact(store: AnyStore, version_id: int, src: Path, filename: str) -> str | None:
    """Copy one baked artifact into the store, or report there was none.

    The existence check, the directory it lands in and the copy itself are all
    filesystem work, so they cross to the worker thread together rather than
    straddling it. A source that is not there creates no directory, exactly as
    when this ran inline.
    """
    if not src.exists():
        return None
    directory = store.version_artifact_dir(version_id)
    with held_dir(directory) as held:
        copy_new(src, held, filename)
    return str(Path(directory) / filename)


def _part_record(step: CatalogStep) -> list[dict] | None:
    """A step's parts as the store keeps a build's, or ``None`` where it names none.

    A step kept in solids keeps where each part places which solid too, as a
    build's parts do, which is what its kept solids are drawn and printed by;
    one that names no parts is called ``part<i>`` as a build calls a part its
    code left unnamed, since the placements cannot be kept without the parts.
    """
    names = step.parts
    if names is None and step.placements is not None:
        names = [f"part{i}" for i in range(len(step.placements))]
    if names is None:
        return None
    parts = [{"index": i, "name": name, "path": [], "color": None} for i, name in enumerate(names)]
    for part, placing in zip(parts, step.placements or (), strict=False):
        part.update(solid=placing.solid, location=list(placing.location))
    return parts


def _read_step_code(item: Path, step: CatalogStep) -> str:
    return step_code_path(item, step).read_text()


def _copy_step_kind(
    store: AnyStore, version_id: int, item: Path, step: CatalogStep, kind: str, keys: list[str]
) -> list[str]:
    """Copy every part of one kind into the store, in part order, or none of them.

    ``keys`` are the kind's artifact keys in part order. The files are named as
    the worker names a build's parts, so a loaded item's directory reads back
    the way a generated one does. A kind with any of its part files missing is
    left out whole, the parts already copied taken back out: the store numbers
    parts in the order they are added, so the parts after a gap would each be
    filed one lower than they are. Each path is checked as its own file is
    opened, not all of them before the first copy. A file of which a build has
    one -- the whole assembly, or its motion -- takes the name the build gives
    it, as a part file does, and so does a kept solid's.
    """
    copied: list[str] = []
    for i, key in enumerate(keys):
        if kind in SOLID_KINDS:
            name = solid_file(kind, i)
        else:
            name = _WHOLE_BUILD_NAMES.get(kind) or f"{exporters.part_name(i, len(keys))}.{kind}"
        dst = _copy_artifact(store, version_id, step_artifact_path(item, step, key), name)
        if dst is None:
            if copied:
                # Taken back through the version's directory held, as each was
                # copied in, never by a path a link in its place would follow.
                with held_dir(store.version_artifact_dir(version_id)) as held:
                    for done in copied:
                        os.unlink(Path(done).name, dir_fd=held)
            return []
        copied.append(dst)
    return copied


def _copy_thumbnail(
    store: AnyStore, version_id: int, item: Path, manifest: CatalogManifest
) -> str | None:
    return _copy_artifact(store, version_id, thumbnail_path(item, manifest), "thumbnail.png")


def _replayed(step: CatalogStep) -> tuple[str, str]:
    """The user's and the assistant's words the loader replays beside ``step``:
    its re-authored transcript where it carries one, else the legacy placeholder."""
    if step.transcript is not None:
        return step.transcript.user_prompt, step.transcript.assistant_message
    return step.instruction, f"Built step {step.index}: {step.instruction}"


async def _take_earlier_load(store: BuildStore, manifest: CatalogManifest) -> int | None:
    """Mark the project a database from before ``catalog_item_id`` loaded this
    item as, and return it; ``None`` where there is none.

    Nothing else ties that project to its item, so loading the item would add a
    second, marked copy beside it, and the first would stay an ordinary editable
    project. A project is taken only where it is shaped exactly as the loader
    writes one (:meth:`~cadless.store.Store.take_earlier_load`); one somebody
    built on, talked to or reverted no longer is. The code is not compared, so
    one loaded from an earlier edition whose words are unchanged is taken too.
    Two so shaped are refused rather than guessed between: the item is not
    loaded beside them, and is marked once all but one are gone. Where none is,
    the local person's unmarked projects of its name are named as it is loaded
    beside them: one can be a load of an edition whose words were changed since,
    which nothing tells from a project of their own.
    """
    steps = [(step.instruction, *_replayed(step)) for step in manifest.steps]
    loads = await store.take_earlier_load(manifest.name, steps, manifest.id)
    found = loads.shaped
    if len(found) > 1:
        raise ValueError(
            f"{manifest.id!r} was loaded as projects {', '.join(map(str, found))} before "
            "catalog items were marked, and none was taken; remove all but one, and the "
            "next start marks the one left"
        )
    if not found:
        if loads.passed:
            logger.warning(
                "%r is loaded beside project(s) %s of its name, none of which replays this "
                "edition's words as a load of it from before catalog items were marked "
                "would. Where one is such a load, it stays an ordinary editable project; "
                "delete it to keep one copy",
                manifest.id,
                ", ".join(map(str, loads.passed)),
            )
        return None
    logger.info(
        "marked project %d as %r, loaded before catalog items were marked", found[0], manifest.id
    )
    return found[0]


async def load_house(
    store: AnyStore,
    ledger: Ledger,
    house_dir: Path,
    *,
    reload: bool = False,
    adopt_earlier: bool = False,
    wait: float | None = None,
    opened: str | None = None,
) -> int | None:
    """Insert one house; return the new project id, or ``None`` if skipped.

    ``wait`` is how long the reading of the item's closure may wait for its
    turn, for a caller that holds something others wait behind; a job's wait
    where it is not given. ``opened`` is the key of the closure's root the
    caller itself just opened this item's script from: the item is then that
    root on the caller's word, and nothing is read to check it.

    Incremental (#23): an already-loaded item whose recorded ``content_hash``
    still matches is skipped; a changed item is reloaded in place. Entries
    recorded before content hashing (no ``content_hash``) keep the legacy
    behavior — always skipped unless ``reload`` is set (without paying for
    a hash).

    An item whose only change is that it was filed with its sizes unconverted
    has its versions' sizes set in place instead of being reloaded: a reload
    makes a new project, and every copy of the old one would lose its source.

    Loaded as the holder of the directory it sits in, regardless of who is
    asking: the build for the catalogue that shipped and the shared received
    one, and a principal for their own received catalogue
    (:mod:`cadless.catalog.holders`), with that holder's ledger in place of
    ``ledger``. Where the files are decides whose the item is, so normalising
    here rather than at each call site is what stops the same item being
    private when it arrived one way and shared when it arrived another. It is
    read-only either way. What a user makes *from* one is theirs, because
    customising is a clone.

    ``adopt_earlier`` marks the project a database from before catalog items were
    marked loaded the item as, rather than adding a second
    (:func:`_take_earlier_load`). It is for a start of the app, and for the
    catalog it ships: a load a person asks for -- an import, the command line --
    leaves an unmarked project alone, whatever it looks like, and so does a
    start's load of an item received, which the person's own project, published
    and imported back, is shaped exactly as a load of.
    """
    house_dir = Path(house_dir)
    holder = await asyncio.to_thread(holder_of, house_dir) or SHARED
    store = catalogue_view(store, holder)
    ledger = ledger.for_holder(holder)
    # Reading the manifest, hashing every step and copying what was baked is far
    # more filesystem work than an event loop should do inline — an import runs
    # while the api service is answering other requests, the worker's among
    # them. Each piece goes to a worker thread on its own, which leaves the
    # order the store and the ledger see exactly as it was.
    manifest = openable(await asyncio.to_thread(load_manifest, house_dir))
    if manifest.id.startswith(_SET_ASIDE):
        raise ValueError(
            f"{house_dir.name}: its id opens as the mark of a loaded copy set aside for its "
            "replacement does, and is not loaded: give the item another id"
        )
    item = await asyncio.to_thread(house_dir.resolve)
    # Whether this item is already loaded is the db's answer, not the ledger's. A
    # ledger that cannot be read would otherwise report every item as absent and
    # import the whole catalog again, leaving the first copy behind as an ordinary
    # editable project.
    loaded_as = await store.project_id_for_catalog_item(manifest.id)
    # Only ever the build's: an earlier load is taken from the catalog that ships.
    if loaded_as is None and adopt_earlier and holder == SHARED:
        loaded_as = await _take_earlier_load(store, manifest)
    content_hash: str | None = None
    if loaded_as is not None and not reload:
        stored = await asyncio.to_thread(_stored_content_hash, ledger, manifest.id)
        if stored is None:
            # Either a legacy entry (pre-#23) or a ledger we cannot read: both
            # mean "no hash to compare", and skipping is what a legacy entry has
            # always done. Re-importing on a bad ledger would be the worse guess.
            await _hold_catalog_node(store, loaded_as, house_dir, manifest)
            return None
        content_hash = await asyncio.to_thread(item_content_hash, house_dir, manifest)
        if stored == content_hash:
            await _hold_catalog_node(store, loaded_as, house_dir, manifest)
            return None
        if stored == await asyncio.to_thread(_hash_before_conversion, house_dir, manifest):
            # The sizes are set before the hash is recorded, so a load stopped
            # between the two sets the same values again next time. A ledger that
            # cannot be read or written, or that is held, leaves the old hash,
            # with the same result.
            await store.set_catalog_geometry(loaded_as, _filed_geometry(manifest))
            try:
                await asyncio.to_thread(ledger.set_content_hash, manifest.id, content_hash)
            except (LedgerUnreadable, LedgerBusy, OSError):
                logger.warning(
                    "converted %s's sizes but could not record it; the next load does it again",
                    manifest.id,
                )
            await _hold_catalog_node(store, loaded_as, house_dir, manifest)
            return None
        reload = True  # content changed on disk: refresh the loaded copy
    # Every step is read, and its params held to what a version records, before
    # anything is written or the loaded copy is cleared for this one: a step
    # refused part-way would leave an item with neither. No check a load from a
    # directory runs reads the code, so this one does.
    codes = [await asyncio.to_thread(_read_step_code, item, step) for step in manifest.steps]
    # Read once a step and kept for its version below: a kit's script is parsed
    # whole each time, in a stretch that holds the process doing it.
    params = [await asyncio.to_thread(extract_params, code) for code in codes]
    for step, read in zip(manifest.steps, params, strict=True):
        unrecorded = unrecordable(read)
        if unrecorded is not None:
            raise ValueError(f"{manifest.id}: {step.code}: {unrecorded}")
    filed_geometry = _filed_geometry(manifest)
    # So is the item's node, which for an opened kit is a reading of its whole
    # closure with a turn to wait for: the one step of a load that a busy
    # machine refuses, taken before there is a row to take back or a loaded
    # copy cleared.
    node = None
    if codes and codes[-1]:
        node = await _node_read(house_dir, manifest, codes[-1], filed_geometry[-1][1], wait, opened)
    if content_hash is None:
        content_hash = await asyncio.to_thread(item_content_hash, house_dir, manifest)
    # The copy this load replaces is not cleared: its project is set aside
    # under another mark and its entry remembered, and both go back if the load
    # stops. Cleared first, a load that then failed left the item with neither
    # copy, and loading the old one again makes it a new project, which every
    # copy made from it no longer links back to.
    aside = None
    if reload and loaded_as is not None:
        aside = await _set_aside(store, ledger, manifest.id, loaded_as)
    try:
        project_id = await _load(
            store,
            ledger,
            house_dir,
            item,
            manifest,
            codes,
            params,
            filed_geometry,
            node,
            content_hash,
            replacing=aside is not None,
        )
    except BaseException:
        if aside is not None:
            # Logged rather than raised, so what stopped the load is what the
            # caller is told; a start puts back what this could not.
            try:
                await _put_back(store, ledger, aside)
            except Exception:
                logger.exception("could not put back the loaded copy of %r", manifest.id)
        raise
    if aside is not None:
        try:
            await store.delete_project(aside.project_id)
        except Exception:
            logger.exception(
                "loaded %r but could not remove project %d, which it replaces",
                manifest.id,
                aside.project_id,
            )
    return project_id


async def _load(
    store: BuildStore,
    ledger: Ledger,
    house_dir: Path,
    item: Path,
    manifest: CatalogManifest,
    codes: list[str],
    params: list[dict],
    filed_geometry: list,
    node: CatalogNode | None,
    content_hash: str,
    *,
    replacing: bool = False,
) -> int:
    """Write the item read by :func:`load_house` into the store and the ledger, and
    return its project's id. Whatever stops it takes the project back out, and
    the item's ledger entry with it unless it is ``replacing`` a copy set
    aside, whose entry that is."""
    # Marked as a catalog item in the same insert that creates it, so there is no
    # moment where it exists on disk as an ordinary, editable project.
    project = await store.create_project(manifest.name, catalog_item_id=manifest.id)
    # An exception or a cancellation from here on takes the row back out before
    # it is passed on. The row says the item is loaded, and with no entry
    # recorded beside it every later load skips it for good, so a load stopped
    # part-way would leave an item missing what it had not reached, which only a
    # reload by hand repairs. A cancellation stops it part-way too, hence
    # ``BaseException``. A process killed outright runs no handler and still
    # leaves the row. The ledger conditions caught below are not failures of the
    # load and do not reach this.
    try:
        session = await store.get_or_create_session(project.id)
        parent: int | None = None
        last_vid: int | None = None
        for step, code, read, (volume, bbox) in zip(
            manifest.steps, codes, params, filed_geometry, strict=True
        ):
            # Surface the script's editable ``params`` block the same way
            # the live generation path does, so catalog items are parametric in the UI.
            version = await store.add_version(
                project.id,
                step.instruction,
                code,
                ok=True,
                volume=volume,
                bbox=bbox,
                parameters=read,
                parent_version_id=parent,
                parts=_part_record(step),
                # Its files were made at its domain's scale, which an edit of a
                # copy of it is built at again.
                export_scale=_mm_per_unit(manifest),
            )
            for kind, keys in step.artifact_parts().items():
                copied = await asyncio.to_thread(
                    _copy_step_kind, store, version.id, item, step, kind, keys
                )
                for dst in copied:
                    await store.add_artifact(version.id, kind, dst)
            user_text, assistant_text = _replayed(step)
            await store.add_message(session.id, "user", user_text)
            await store.add_message(
                session.id,
                "assistant",
                assistant_text,
                version_id=version.id,
            )
            parent = version.id
            last_vid = version.id

        if last_vid is not None:
            await store.set_current_version(project.id, last_vid)
            if node is not None:
                await store.record_catalog_node(last_vid, node.key, node.document, node.interface)
        # The baked item thumbnail (#21) rides on the final version so the API can
        # serve it through the ordinary per-version artifact route.
        has_thumbnail = False
        if manifest.thumbnail and last_vid is not None:
            dst = await asyncio.to_thread(_copy_thumbnail, store, last_vid, item, manifest)
            if dst is not None:
                await store.add_artifact(last_vid, "thumbnail", dst)
                has_thumbnail = True
        source = await asyncio.to_thread(read_source_json, house_dir)
        # Recording the display metadata comes after the item is in and marked, and a
        # ledger that cannot be read or written must not undo that: the project is
        # loaded and read-only either way, and what is missing is what the catalog
        # panel shows about it, while a ledger that stays unusable -- a lock file
        # another user made, a full disk -- would undo every load on every retry.
        #
        # `LedgerBusy` joins it for the same reason: waiting the other writer out is
        # what must not happen here, since this runs with the import gate held
        # (`backend/routers/packages.py`).
        #
        # What is left behind outlasts the next start. A row saying "already loaded"
        # with no entry beside it is skipped above for good — `clear_house` says the
        # same thing from the other end — so the item lists under its project's name
        # with no tags, no category, no thumbnail and a step count of zero, and the
        # whole listing reports its details as incomplete. `catalog reload` is what
        # rewrites them, which is the remedy the startup path already names for the
        # same state after an unreadable ledger is moved aside.
        try:
            await asyncio.to_thread(
                ledger.record,
                manifest.id,
                len(manifest.steps),
                name=manifest.name,
                domain=manifest.domain,
                category=manifest.category,
                tags=manifest.tags,
                description=manifest.description,
                thumbnail=has_thumbnail,
                source=source,
                content_hash=content_hash,
            )
        except (LedgerUnreadable, OSError):
            logger.exception("loaded %s but could not record its catalog details", manifest.id)
        except LedgerBusy:
            # A condition this asked for, not a fault: reported at the level the
            # clear path uses for the same thing, without a traceback that would
            # read as a crash on every import a CLI run happened to overlap.
            logger.warning(
                "loaded %s but another process held the catalog ledger; "
                "its details are missing until `catalog reload`",
                manifest.id,
            )
    except BaseException:
        # A clear that fails too is logged rather than raised, so what stopped
        # the load is what the caller is told.
        try:
            if replacing:
                # The entry is the copy's that was set aside, which takes its
                # id back next: only this load's row goes. Cleared with it, a
                # process killed before the entry was written again left that
                # copy listed with no catalog details.
                await store.delete_project(project.id)
            else:
                await _clear(store, ledger, manifest.id)
        except Exception:
            logger.exception("could not take back the part-loaded row of %r", manifest.id)
        raise
    return project.id


#: What stands before a catalog item's id on the project of a loaded copy while
#: the load that replaces it runs: the project stays a catalog item, read-only,
#: and no longer answers to the id. No item a store already holds reads as a
#: copy set aside (:mod:`cadless.catalog.aside`); an item read from a catalog
#: directory, which is held to no length, is refused where its id opens with it.
_SET_ASIDE = aside_module.MARK


@dataclass(frozen=True)
class _Aside:
    """A loaded copy set aside for the load that replaces it: its project, and
    the ledger entry it had, ``None`` where it had none that could be read."""

    house_id: str
    project_id: int
    entry: dict | None


async def _set_aside(store: BuildStore, ledger: Ledger, house_id: str, project_id: int) -> _Aside:
    """Take the id ``house_id`` off the project loaded as it, for the load that
    replaces it, leaving the project and everything that links to it."""
    try:
        entry = await asyncio.to_thread(ledger.get, house_id)
    except LedgerUnreadable:
        entry = None
    mark = _SET_ASIDE + house_id
    # One a stopped process left under the same mark is older than the copy
    # being set aside now, and nothing answers to it.
    stale = await store.project_id_for_catalog_item(mark)
    if stale is not None:
        await store.delete_project(stale)
    await store.set_catalog_item_id(project_id, mark)
    return _Aside(house_id, project_id, entry)


async def _put_back(store: BuildStore, ledger: Ledger, aside: _Aside) -> None:
    """Give the copy set aside its id and its ledger entry again, as they were."""
    await store.set_catalog_item_id(aside.project_id, aside.house_id)
    if aside.entry is not None:
        try:
            await asyncio.to_thread(ledger.put_back, aside.house_id, aside.entry)
        except (LedgerUnreadable, LedgerBusy, OSError):
            # The project is back and read-only either way; what is missing is
            # what the catalog panel shows about it, as after any such load.
            logger.warning(
                "put back %s but could not record its catalog details again", aside.house_id
            )


async def settle_set_aside(store: AnyStore, ledger: Ledger) -> None:
    """Settle what a process stopped while replacing a loaded item left set aside,
    in every holder's catalogue (:func:`_settle_set_aside`)."""
    for holder, _ in await asyncio.to_thread(lambda: list(holder_roots())):
        await _settle_set_aside(catalogue_view(store, holder), ledger.for_holder(holder))


async def _settle_set_aside(store: BuildStore, ledger: Ledger) -> None:
    """Settle what a process stopped while replacing a loaded item left set aside.

    For a start, before the catalog is loaded. Where nothing answers to the
    item's id and its ledger entry still stands, the replacement never loaded:
    the copy set aside takes its id back, and the load that follows compares it
    with what is on disk as it does any loaded item. Otherwise it is removed:
    the replacement is loaded, or the entry it would be compared by is gone and
    the item is loaded afresh.
    """
    for project_id, marked in (await store.catalog_item_ids()).items():
        if not marked.startswith(_SET_ASIDE):
            continue
        house_id = marked[len(_SET_ASIDE) :]
        entry = await asyncio.to_thread(_stored_content_hash, ledger, house_id)
        if await store.project_id_for_catalog_item(house_id) is None and entry is not None:
            await store.set_catalog_item_id(project_id, house_id)
            logger.warning("put back %s, set aside by a replacement that was cut short", house_id)
        else:
            await store.delete_project(project_id)
            logger.warning("removed a copy of %s a replacement cut short left aside", house_id)


async def _node_read(
    house_dir: Path,
    manifest: CatalogManifest,
    code: str,
    size: Sequence[float] | None,
    wait: float | None = None,
    opened: str | None = None,
) -> CatalogNode | None:
    """The node of the item in ``house_dir`` (:func:`_node_of`), or ``None`` where
    it holds none a search finds, which is logged. Raises
    :class:`CatalogImportUnavailable` where its closure could not be read now:
    busy, closing, or the reading failed. That says nothing of the item, so
    whoever asked for the load is told the machine could not, rather than
    handed an item without its tree."""
    try:
        return await asyncio.to_thread(_node_of, house_dir, manifest, code, size, wait, opened)
    except (ValueError, LookupError):
        logger.warning("%s holds no node a search finds", manifest.id, exc_info=True)
        return None


def _node_of(
    house_dir: Path,
    manifest: CatalogManifest,
    code: str,
    size: tuple | None,
    wait: float | None = None,
    opened: str | None = None,
) -> CatalogNode:
    """The node of the catalog item in ``house_dir``, whose last script is ``code``.

    The schema-2 root it opens, where its ``source.json`` names the closure of a
    format-2 import and the store holds that closure whole and it flattens to
    exactly ``code`` -- or, for an item imported before provenance named one,
    where a stored root of the item's id does -- then the item is that root,
    and its node carries the
    root's declared interface and offers
    (:func:`~cadless.catalog.catalog_node.item_node`). The check is what makes
    the claim safe to take: any package may name a closure, but only the
    opening of one is its flattened script. It is not made for the root
    ``opened`` names, which is the caller's own opening and no package's
    claim. Otherwise its ladder's node.
    """
    source = read_source_json(house_dir) or {}
    named = source.get("closure")
    root = named.get("root") if isinstance(named, dict) else None
    if isinstance(root, str):
        roots = [root]
    elif _received(house_dir):
        # Imported before provenance named the closure: a stored root of the
        # item's id is tried, and taken by the same check.
        roots = stored_roots_named(manifest.id)
    else:
        roots = []
    for key in roots:
        items = stored_closure(key)
        if items is None:
            logger.info("%s's closure %s is not held whole", manifest.id, key)
            continue
        if key == opened:
            # The caller wrote ``code`` from this closure itself, in the import
            # this load ends: writing it again would prove what it was told,
            # under a gate, at the cost of the import where the lane is busy.
            return item_node(items[key], items, size)
        try:
            # On a longer clock than the import that wrote the script had: the
            # same one would drop the tree of a kit that import only just took.
            # In a process of its own, so the recipes of a whole kit are never
            # parsed in this one.
            if flatten(items, key, seconds=MOST_LOAD_SECONDS, wait=wait).code == code:
                return item_node(items[key], items, size)
        except (FlattenRefused, ValueError):
            # What the closure is, not what this machine was doing: a reading
            # that had no turn or failed is raised (`CatalogImportUnavailable`),
            # since the node written here is written once and a ladder's would
            # lose the item its tree for good.
            logger.warning("%s's closure %s cannot be read", manifest.id, key, exc_info=True)
            continue
        logger.info("%s is not the opening of the closure %s", manifest.id, key)
    return ladder_node(house_dir, manifest, code, size)


def _received(house_dir: Path) -> bool:
    """Whether ``house_dir`` is an item imported to this machine, not one bundled."""
    try:
        return is_received(house_dir)
    except OSError:
        return False


async def _hold_catalog_node(
    store: BuildStore,
    project_id: int,
    house_dir: Path,
    manifest: CatalogManifest,
) -> None:
    """Have the catalog item's current version hold its node, unless it holds one.

    Asked on every load that skips an item already loaded, so an item loaded
    before catalog versions held nodes, or whose node could not be read then,
    is given its own at the next start; and only where it holds none, so the
    node of a version is written once (:func:`_node_of`). Best effort, as the
    ledger's details are: the item is loaded and read-only either way, and what
    a node that is not recorded costs is that a search does not find it, which
    is logged.
    """
    project = await store.get_project(project_id)
    if project is None or project.current_version_id is None:
        return
    version = await store.get_version(project.current_version_id)
    if version is None or not version.code:
        return
    if await store.catalog_node_of(version.id) is not None:
        return
    try:
        node = await asyncio.to_thread(_node_of, house_dir, manifest, version.code, version.bbox)
        await store.record_catalog_node(version.id, node.key, node.document, node.interface)
    except (ValueError, LookupError):
        logger.warning(
            "%s's version %d holds no node a search finds", manifest.id, version.id, exc_info=True
        )
    except CatalogImportUnavailable:
        # The closure could not be read now: busy, closing, or the reading
        # failed. No node is written, so the next start asks again.
        logger.warning(
            "%s's version %d holds no node yet: its closure could not be read now",
            manifest.id,
            version.id,
        )


def _stored_content_hash(ledger: Ledger, house_id: str) -> str | None:
    """The recorded content hash, or ``None`` if there isn't one to compare.

    A ledger we cannot read has no hash to offer, and saying so is more useful
    here than propagating the parse error: incremental reload is an optimisation,
    and losing it degrades to "skip", never to "import a second copy".
    """
    try:
        entry = ledger.get(house_id)
    except LedgerUnreadable:
        logger.warning("catalog ledger unreadable; skipping change detection for %s", house_id)
        return None
    return entry.get("content_hash") if entry else None


async def clear_house(store: AnyStore, ledger: Ledger, house_id: str, *, holder: str) -> bool:
    """Delete a catalog house's project and its ledger entry. Self-heals either half.

    Which project to delete comes from the db, where the ledger used to be asked —
    an unreadable one made a loaded item undeletable, and a reload would then add a
    second copy beside the one it could not clear. Both halves are cleared
    independently, and having found only one of them still counts as having cleared
    the item: a project whose entry went missing is as much a leftover as an entry
    whose project was deleted behind its back, and neither should survive a clear.

    The project row goes first, and which half that is decides what an
    interruption costs. Stopping in between leaves the row gone and the entry
    stale, and whether an item is loaded is the row's answer — so the next start
    reads that as "not loaded" and builds the item again, entry and all.
    Forgetting the entry first would leave the opposite half: a row still saying
    "already loaded" with no recorded hash to compare against, which `load_house`
    skips for good. The item would sit there read-only and detail-less until
    somebody reloaded it by hand, which is not something the app offers a way to
    ask for.
    Cleared as ``holder``, matching :func:`load_house`: its row and its ledger's
    entry, and nobody else's. A holder's catalogue item is the holder's, so
    clearing one reaches that row and stops there — a user's own project is not
    a catalogue item and is not this function's to delete, whichever store it
    was handed, and neither is another holder's copy of the same id.
    """
    return await _clear(catalogue_view(store, holder), ledger.for_holder(holder), house_id)


async def _clear(store: BuildStore, ledger: Ledger, house_id: str) -> bool:
    """:func:`clear_house`, in a holder's own view and ledger."""
    project_id = await store.project_id_for_catalog_item(house_id)
    if project_id is not None:
        await store.delete_project(project_id)  # ignore bool: may already be gone
    forgot = await asyncio.to_thread(_forget, ledger, house_id)
    return project_id is not None or forgot


def _forget(ledger: Ledger, house_id: str) -> bool:
    """Drop a ledger entry if there is one, saying whether there was.

    Tolerates a ledger that cannot be read, or one another process is mid-write
    in: by the time this runs the project row is already gone, so the item is
    cleared as far as anything deciding read-only access is concerned, and what
    is left behind is a metadata entry the next load overwrites. Waiting the
    other writer out is not on offer — a clear reached from an import holds the
    import gate, so this must not park behind a process it knows nothing about.
    """
    try:
        if ledger.get(house_id) is None:
            return False
        ledger.remove(house_id)
    except LedgerUnreadable:
        logger.warning("catalog ledger unreadable; left a stale entry for %s", house_id)
        return False
    except LedgerBusy:
        logger.warning(
            "catalog ledger held by another process; left a stale entry for %s", house_id
        )
        return False
    return True


async def remove_imported_house(
    store: AnyStore, ledger: Ledger, house_id: str, *, holder: str
) -> bool:
    """Take ``holder``'s received item off this machine: project, ledger entry,
    and files.

    Only ``holder``'s own: an item of this id another holder received, the
    shared catalogue's among them, is left as it is.

    ``False`` for an id no received item answers to — a bundled one among them.
    Those ship with the image on a read-only mount, and clearing one would last
    only until the next load walked that root again.

    The project goes before the files. `import_package` refuses an id the store
    already holds a project for *and* a directory that still exists, so stopping
    between the two the other way round would leave the item impossible to remove
    and impossible to receive again — the dead end this exists to close. In this
    order an interruption leaves the files behind for the next load to pick back
    up, which marks a fresh project for them. (What the refusal reads is the
    ``catalog_item_id`` column; the ledger entry `clear_house` also drops is the
    item's display metadata, and losing it early — with the row already gone,
    which is the order `clear_house` keeps — costs nothing a load will not
    rewrite.)

    `discard_item_dir` keeps that true for a delete that fails rather than one
    that is interrupted: it moves the directory out of the scanned root before
    trying to delete it, so a failure cannot leave a half-deleted item sitting
    where the next import would refuse to write.
    """
    item_dir = await asyncio.to_thread(partial(imported_item_dir, house_id, holder=holder))
    if item_dir is None:
        return False
    # ignore bool: the entry may already be gone
    await clear_house(store, ledger, house_id, holder=holder)
    await asyncio.to_thread(discard_item_dir, item_dir)
    return True


async def load_all(
    store: AnyStore,
    ledger: Ledger,
    catalog_dir: Path,
    *,
    reload: bool = False,
    adopt_earlier: bool = False,
) -> dict[str, int | None]:
    """Load every item in a directory; return each one's new project id or None.

    ``adopt_earlier`` reaches :func:`load_house`.

    One unreadable item costs only itself. `discover_houses` counts any
    directory holding a manifest, and items arrive from outside now as well as
    being authored here — so a manifest this version cannot parse is not
    necessarily one anybody here wrote, and it must not take the rest of
    somebody's catalog down with it. A failure is logged rather than raised, and
    that item gets the same ``None`` a skipped one gets: this reports what was
    newly loaded, and neither of them was.
    """
    results: dict[str, int | None] = {}
    for house_id in discover_houses(catalog_dir):
        item_dir = Path(catalog_dir) / house_id
        try:
            results[house_id] = await load_house(
                store, ledger, item_dir, reload=reload, adopt_earlier=adopt_earlier
            )
        except Exception:
            logger.exception("catalog item could not be loaded: %s", item_dir)
            results[house_id] = None
    return results


async def clear_all(store: AnyStore, ledger: Ledger) -> list[str]:
    """Clear every loaded item of the shared catalog.

    The shared catalogue's alone: a principal's received items are theirs, and
    this is the command line's, run as this machine's own user.

    What is loaded comes from the db, so clearing still works — and still reaches
    everything — when the ledger cannot be read. Ledger-only ids are swept too:
    they are the leftovers of a project deleted without being cleared, and a clear
    that walked one source would leave whichever half the other knew about.
    """
    cleared: list[str] = []
    for house_id in sorted(await _clearable_ids(system_view(store), ledger)):
        if await clear_house(store, ledger, house_id, holder=SHARED):
            cleared.append(house_id)
    return cleared


async def _clearable_ids(store: AnyStore, ledger: Ledger) -> set[str]:
    """Every catalog id either source knows about."""
    ids = set((await store.catalog_item_ids()).values())
    try:
        ids |= set(await asyncio.to_thread(ledger.entries))
    except LedgerUnreadable:
        logger.warning("catalog ledger unreadable; clearing only what the db records")
    return ids


def _move_to_installers(ledger: Ledger) -> list[tuple[str, str]]:
    """Move each item of the shared received root whose ``source.json`` names a
    principal other than this machine's own user into that principal's root,
    where it sits as it sat; each id moved, and whose root it went to.

    One rename each, within the data directory, so an item is in one root or
    the other and never in both or neither. One that cannot be moved, or whose
    place is taken, stays shared, logged.

    The installer is written into the item's shared ledger entry before the
    rename, and an item whose entry cannot be written stays shared: that entry
    is all :func:`_refile_moved` has to find the build's row of a moved item
    by, and a row it never finds stays the build's, read by everybody, while
    the files are the principal's alone.
    """
    shared = received_root(SHARED)
    moved: list[tuple[str, str]] = []
    for item_id, item_dir in received_items_of(SHARED):
        installer = installer_of(item_dir)
        holder = holder_for(installer) if installer is not None else SHARED
        if holder == SHARED:
            continue
        try:
            target = claim_root(holder) / item_dir.relative_to(shared)
            if target.exists():
                logger.warning(
                    "left %s shared: its place in its installer's catalogue is taken", item_dir
                )
                continue
            _write_installer(ledger, item_id, item_dir, installer)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(item_dir, target)
        except (OSError, ValueError, LedgerBusy, LedgerUnreadable):
            logger.exception("could not move %s into its installer's catalogue", item_dir)
            continue
        moved.append((item_id, holder))
    return moved


def _write_installer(ledger: Ledger, item_id: str, item_dir: Path, installer: str) -> None:
    """Make ``item_id``'s shared ledger entry name ``installer``, carrying the
    item's ``source.json`` as a load records it; an entry that already does is
    left as it is. An entry the ledger had lost becomes one of nothing else,
    so no details are claimed for it."""
    entry = ledger.get(item_id)
    entry = entry if isinstance(entry, dict) else {}
    source = entry.get("source")
    if isinstance(source, dict) and source.get(INSTALLED_BY) == installer:
        return
    ledger.put_back(item_id, {**entry, "source": read_source_json(item_dir)})


def _move_back(item_id: str, holder: str) -> None:
    """Put ``item_id``'s files back from ``holder``'s root in the shared one, where
    :func:`_move_to_installers` found them, so the item is as an earlier release
    left it until a start can give it whole.

    Otherwise a load of the principal's root would make them a project of their
    own beside the build's, which a later start could file only by dropping one
    of the two, and with it the link every copy made from that one holds.
    """
    item_dir = imported_item_dir(item_id, holder=holder)
    if item_dir is None:
        return
    try:
        target = received_root(SHARED) / item_dir.relative_to(received_root(holder))
        if target.exists():
            logger.error(
                "could not put %s back: its place in the shared catalogue is taken", item_dir
            )
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(item_dir, target)
    except (OSError, ValueError):
        logger.exception("could not put %s back in the shared catalogue", item_dir)


async def _refile_moved(store: AnyStore, ledger: Ledger, entries: dict) -> list[str]:
    """File under its holder what was loaded of each item :func:`_move_to_installers`
    moved: its project and its ledger entry. The ids filed.

    What says an entry is a moved item's is the entry itself: it names the
    installer in its copy of ``source.json``, the installer's root holds the
    id, and the shared root no longer does. That entry is removed last, so a
    process stopped partway leaves it, and the next start finishes the rest.
    An item that cannot be filed while the build's project still stands for
    it is put back (:func:`_move_back`), to be given at a later start.
    """
    build = system_view(store)
    shared = {item_id for item_id, _ in await asyncio.to_thread(received_items_of, SHARED)}
    held: dict[str, set[str]] = {}
    filed: list[str] = []
    for item_id, entry in entries.items():
        source = entry.get("source") if isinstance(entry, dict) else None
        installer = source.get(INSTALLED_BY) if isinstance(source, dict) else None
        if not isinstance(installer, str) or holder_for(installer) == SHARED:
            continue
        holder = holder_for(installer)
        if item_id in shared:
            continue
        if holder not in held:
            held[holder] = {i for i, _ in await asyncio.to_thread(received_items_of, holder)}
        if item_id not in held[holder]:
            continue
        try:
            await _refile(build, catalogue_view(store, holder), ledger, item_id, entry, holder)
        except (LedgerBusy, LedgerUnreadable, OSError, sqlite3.Error):
            logger.exception("could not give %s to the principal who placed it", item_id)
            # Only while the build's project still stands for the files: once it
            # is the principal's, the item is theirs, and the entry left behind
            # is removed by a later start. Nor are files put back that no start
            # moved, behind an entry an earlier removal could not clear.
            if await build.project_id_for_catalog_item(item_id) is not None:
                await asyncio.to_thread(_move_back, item_id, holder)
            continue
        filed.append(item_id)
    return filed


async def _refile(
    build: BuildStore, own: BuildStore, ledger: Ledger, item_id: str, entry: dict, holder: str
) -> None:
    """File one moved item under ``holder``: its ledger entry, then its project,
    then the shared entry's removal.

    The build's project is the one kept: it is the item as it was loaded, and
    every copy made of it links to it. A project the principal's own load made
    of it meanwhile goes, as a copy of nothing anyone else holds.
    """
    theirs = ledger.for_holder(holder)
    # Details only where a load recorded them: an entry that is the installer
    # alone (:func:`_write_installer`) would have the listing claim details it
    # does not have.
    if "step_count" in entry and await asyncio.to_thread(theirs.get, item_id) is None:
        await asyncio.to_thread(theirs.put_back, item_id, entry)
    shared_row = await build.project_id_for_catalog_item(item_id)
    if shared_row is not None:
        own_row = await own.project_id_for_catalog_item(item_id)
        if own_row is not None:
            await own.delete_project(own_row)
        await own.set_catalog_item_id(shared_row, item_id)
    await asyncio.to_thread(ledger.remove, item_id)


async def move_received_to_holders(store: AnyStore, ledger: Ledger) -> list[str]:
    """Give each principal the received items an earlier release placed in the
    shared catalogue for them; the ids given.

    Before every principal had a catalogue of their own, what anyone received
    was placed in the shared one, recording who placed it. Each such item
    moves to that principal, files, project and ledger entry, so it is theirs
    as what they receive now is. An item recording this machine's own user, or
    nobody (one placed before placers were recorded), stays shared.

    Run at a start, before the loads: it is idempotent, and a start after one
    stopped partway finishes what that one began. An item that cannot be
    given whole stays shared, as it was.
    """
    moved = await asyncio.to_thread(_move_to_installers, ledger)
    try:
        entries = await asyncio.to_thread(ledger.entries)
    except (LedgerBusy, LedgerUnreadable, OSError):
        for item_id, holder in moved:
            await asyncio.to_thread(_move_back, item_id, holder)
        raise
    return sorted(await _refile_moved(store, ledger, entries))


async def backfill_catalog_item_ids(store: Store, ledger: Ledger) -> int:
    """Copy a legacy ledger's project mapping onto ``projects.catalog_item_id``.

    For databases loaded before the column existed: their catalog items are
    ordinary-looking rows until this runs, so it runs at startup before anything
    serves a request. The ``project_id`` it reads is only written by versions that
    predate the column — on a ledger written since, there is none and there is
    nothing to do. Idempotent besides: only rows still holding NULL are touched,
    so a project a user cloned or a catalog item somebody cleared is left alone.
    Returns how many rows it marked.

    Raises :class:`LedgerUnreadable` if the ledger cannot be parsed. The caller
    decides what to do about that; marking nothing and carrying on would leave
    every catalog item editable, which is the outcome worth refusing.
    """
    entries = await asyncio.to_thread(ledger.entries)
    marked = 0
    for house_id, entry in entries.items():
        project_id = entry.get("project_id")
        if project_id is None:
            continue
        project = await store.get_project(project_id)
        if project is None or project.catalog_item_id is not None:
            continue
        await store.set_catalog_item_id(project_id, house_id)
        marked += 1
    if marked:
        logger.info("marked %d project(s) as catalog items from the ledger", marked)
    return marked


async def list_state(store: AnyStore, catalog_dir: Path) -> list[dict]:
    """One row per discovered house with whether it is currently loaded.

    "Loaded" means a project answers to that catalog id, which is a question for
    the db. Asking the ledger instead would report items as absent whenever that
    file was damaged, and as present whenever an entry outlived its project.

    Answers without creating a database. Nothing here is loaded until something
    loads it, so no store is the same answer as an empty one — and a command that
    only reports should not leave a database behind where the caller had none, in
    a directory it may not even be able to write. An older one it does find is
    brought up to date, since that is what reading its columns requires.
    """
    loaded: dict[str, int] = {}
    if Path(store.db_path).exists():
        await store.init()
        loaded = {
            house_id: pid for pid, house_id in (await system_view(store).catalog_item_ids()).items()
        }
    return [
        {"id": house_id, "loaded": house_id in loaded, "project_id": loaded.get(house_id)}
        for house_id in discover_houses(catalog_dir)
    ]
