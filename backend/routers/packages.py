"""Taking in a package this machine was handed.

A `.cls` arrives here one of two ways: someone passed the file along — on a
drive, in a chat — or a build asked some service for it. The first needs
nothing but the file, and this module is the whole of that path. The second is
that build's business up to the moment it has bytes, and from there it hands
them to `place_package` below rather than carrying its own copy of these checks.

That split is why this is not part of whatever router does the fetching. What a
package must satisfy before it joins the catalog does not depend on where it
came from, and a build that fetches from nowhere still has to be able to open
one it was given. Two entrances, one set of checks, and the one that drifted
would be the one nobody was reading.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response

from backend.catalog_state import caller_holder, ledger_for
from backend.deps import get_principal, get_store
from backend.gate import turn
from backend.jobs import Jobs, JobsFull
from backend.unstoppable import to_completion
from cadless.catalog import importer, leafwise
from cadless.catalog.confined import ReadingBusy, ReadingUnsupported, gated_once, opened
from cadless.catalog.holders import received_root
from cadless.catalog.importer import (
    MOST_HELD_BYTES_PER_SOURCE,
    MOST_HELD_ITEMS_PER_SOURCE,
    CatalogImportConflict,
    CatalogImportError,
    CatalogImportNoBuilder,
    CatalogImportTooLarge,
    CatalogImportUnavailable,
    ClosureOpening,
    ImportResult,
    Occupation,
    StagedImport,
    Verifier,
    check_package,
    check_unread,
    discard_item_dir,
    discard_set_aside,
    discard_staged,
    fill_thin,
    import_closure,
    keep_unrestored,
    may_change,
    occupants_of,
    place_staged,
    put_back,
    refuse_past_source_quota,
    refuse_past_store_caps,
    remove_stored_item,
    set_aside,
    stage_package,
)
from cadless.catalog.ledger import Ledger
from cadless.catalog.loader import clear_house, load_house
from cadless.catalog.pack import (
    CLOSURE_FORMAT,
    MAX_UNCOMPRESSED_BYTES,
    ClsError,
    ClsPackage,
    read_cls,
)
from cadless.catalog.rebuild import IMPORT_BUDGET_SECS
from cadless.identity import LOCAL, Principal
from cadless.scoped_store import ScopedStore

router = APIRouter(prefix="/packages", tags=["packages"])

# Where what this machine knows of a failed replacement goes: paths under the
# data directory are not told to whoever sent the package.
logger = logging.getLogger(__name__)


class _Placed(NamedTuple):
    """A package placed in the catalog, and what it was placed over."""

    imported: ImportResult
    #: What answered to the ids it replaced; their records are still there.
    replaced: list[Occupation]
    #: Each directory moved out of its way, as (where it went, where it was).
    aside: list[tuple[Path, Path]]


# What a received package may weigh. The reader will not expand an archive past
# `MAX_UNCOMPRESSED_BYTES`, so a container heavier than everything it could
# legally hold is not one of ours — and refusing it as it arrives is what keeps
# the check from spending the memory it exists to save.
MAX_IMPORT_BYTES = MAX_UNCOMPRESSED_BYTES

# How many packages may be arriving at once. Distinct from `import_gate`, which
# serialises writing to the catalog and is reached only after a body has been
# received in full: this is about how much a machine holds open on behalf of
# callers who have not signed in. Unlike the timeouts below, this one is read
# once — the semaphore built from it is kept on the app — so moving it in a test
# only takes effect before that app has served an import.
#
# Two, because this multiplies what an import holds unpacked: a package that
# unpacks to the ceiling is held for as long as its job runs, so this is one
# of the numbers the container's memory limit is set against — see the api
# service in `docker-compose.yml`. It does not multiply what reading a
# package's code holds: that is done one package at a time, in a process of
# its own (`cadless.catalog.confined`). Raising it costs
# more than it looks: the catalog write is serialised behind `import_gate`
# anyway, so what more of these buys is overlapping reads of archives, not
# imports that finish sooner.
MAX_CONCURRENT_IMPORTS = 2

# How many imports may be running as jobs at once, across every caller. A
# running one holds an admission place, so it is `MAX_CONCURRENT_IMPORTS`, not
# this, that bounds the packages held in memory; this is the registry's own
# bound, kept in case that ever changes.
MAX_IMPORT_JOBS = 64

# How many imports one caller holds at once, running and settled together. A
# caller at this bound has its own oldest settled import dropped for a new one,
# so one caller sending import after import cannot fill the registry for
# everybody else. A build with no principal resolver has one caller.
MAX_IMPORT_JOBS_PER_CALLER = 8

# How many imports this app holds at once, everybody's, running and settled. A
# settled one is a few hundred bytes of answer; past this the oldest settled
# one is dropped, one already read before one that was not.
MAX_IMPORT_JOBS_HELD = 256

# How long a settled import stays readable. Long enough for a page that lost
# its connection while reading it — a laptop that slept — to come back to the
# answer, and short enough that the registry empties itself without anyone
# reading it.
IMPORT_JOB_KEEP_SECS = 30 * 60.0

# How long an import job may wait for its turn at `import_gate` before it is
# refused as busy, with nothing written. Only the wait is cut there: once it has
# its turn, its rebuild runs on the budget `IMPORT_BUDGET_SECS` sets, and
# stopping it partway is exactly what `_place_read` is built to prevent. Two
# budgets: the one import admitted alongside it holds the gate for its rebuild,
# one budget; the second is for what else takes the gate — a catalog removal,
# an import through `place_package` — and for a rebuild running past its budget
# by one step's clock. Counted from when the package's code has been read, which
# happens before the gate is asked for and takes its own turn. Not a promise
# that the wait ends in a turn: a gate busy for longer is answered with a busy
# refusal, which says when to send it again.
IMPORT_TURN_SECS = MAX_CONCURRENT_IMPORTS * IMPORT_BUDGET_SECS

# How long the load of an imported item waits for its turn at reading the
# item's closure, where it has to read it. It waits with `import_gate` held, so
# every other import and every removal from the catalog waits with it: short,
# and then answered as busy with everything it placed taken back. A kit this
# import opened is not read again, so only an item whose closure was stored
# by an earlier import is: a package's rebuild is never taken back for it.
MOST_WAIT_AT_THE_GATE = 120.0

# How long a package waits for its turn before being turned away. A wait here
# costs a connection and nothing else — the body has not been read yet — so it
# is worth absorbing a short burst rather than refusing one.
IMPORT_ADMISSION_TIMEOUT = 5.0

# How long a package has to finish arriving once it has a place. Generous for
# what this endpoint is for — the app publishes on the loopback address, and the
# largest package in the bundled catalog is under a megabyte — while bounding
# how long any one caller can occupy a place it is not using. Without it the
# admission limit above becomes the thing worth attacking rather than the thing
# doing the protecting.
IMPORT_BODY_TIMEOUT = 120.0

# How much of a package is held in memory before the rest of it goes to disk.
# Every package in the bundled catalog is comfortably under this, so the usual
# import never writes a file; the ceiling above is a hundred and fifty times
# larger, and it is the packages approaching *that* which this keeps out of
# memory. Read as a module attribute so a test can move it.
SPOOL_THRESHOLD_BYTES = 4 * 1024 * 1024

# An imported item records the name of the file it came out of. That name is
# someone else's text: it is shown, and control characters in it would render
# as anything at all here and in the document the item keeps.
MAX_ORIGIN_LENGTH = 128
_UNPRINTABLE = re.compile(r"[\x00-\x1f\x7f]")

# How much a build may ask to have recorded beside an item it places, as JSON:
# the ids its source answers for, never anything near the size of a package.
MAX_RECORDED_BYTES = 16 * 1024

# What a package may arrive as. None of these are a type a form can be submitted
# as, which is the point: it is what makes a browser ask permission before
# sending one from another site.
PACKAGE_CONTENT_TYPES = frozenset(
    {"application/octet-stream", "application/zip", "application/x-zip-compressed"}
)


@router.post("/import", status_code=202)
async def import_catalog(
    request: Request,
    filename: str = "",
    expected_digest: str = "",
    store: ScopedStore = Depends(get_store),
) -> dict[str, Any]:
    """Take a `.cls` someone sent, check it, and start putting it in the catalog.

    No sign-in, deliberately. A package handed over directly — on a drive, over
    a chat — went through no upload gate anywhere, and that is exactly the
    delivery with nothing else in front of it. Asking for an account here
    would turn away the one case this endpoint exists for.

    The body is the package itself rather than a form field: there is one file,
    and a multipart parser is a dependency this project does not carry.
    ``expected_digest`` is what the sender says the package hashes to; it is the
    only thing that notices an edit made after whoever published it let go.

    Answers with a job rather than with the item. Reading a package's code and
    rebuilding every step take minutes, longer than a proxy in front of this
    holds a request open, and an answer the edge timed out is a failure reported
    for an import that went on to land. So this request refuses only what a
    package can be refused for without a line of its code being read -- its
    type, its size, its archive and digest, its manifest, a code cap passed, a
    taken id, an engine with no build worker -- and everything else runs as a
    job whose id is the answer: ``GET /packages/import/{id}`` reads it. Code the
    gate refuses, a kit that cannot be opened as one script and a step that no
    longer builds are all refusals of that job, each with the status and the
    sentence this request would have answered with had it waited.
    """
    _require_package_type(request.headers.get("content-type", ""))
    jobs = import_jobs(request.app)
    owner = store.principal.key
    if not jobs.has_room(owner):
        raise _too_many_jobs()
    admissions = await _admission(request, owner)
    # The place is the job's once it starts, and given back when it settles:
    # a pending import holds its package in memory, so the admission limit is
    # what bounds those, as it bounded the imports a request used to wait on.
    handed_over = False
    kit_turn = _NO_KIT
    try:
        package = await _read(
            await _received(request), expected_digest=expected_digest or None, closing=True
        )
        origin = _origin(filename)
        app = request.app
        # Held to its end like the read: the check runs in a worker thread
        # with the package, and a cancelled request giving its place back then
        # would let another package be read while this one is still held.
        await to_completion(_check_unread(store, package))
        progress = None
        if package.format_version == CLOSURE_FORMAT:
            # A kit is rebuilt a leaf at a time, over minutes or hours: whoever
            # reads the job is told how far it has come. One kit at a time, so
            # a second is refused here, before it has a job.
            kit_turn = _kit_turn(app, package)
            progress = leafwise.Progress()
            place = partial(_place_closure, progress=progress, kit_turn=kit_turn)
        else:
            place = _place_read

        async def work(deadline: float, closing: asyncio.Event) -> dict[str, Any]:
            try:
                return await place(
                    app,
                    store,
                    package,
                    origin=origin,
                    recorded=None,
                    expected_digest=expected_digest or None,
                    overwrite=False,
                    turn_deadline=deadline,
                    closing=closing,
                )
            finally:
                kit_turn.release()
                admissions.release()

        try:
            job_id = jobs.start(owner, work, progress=None if progress is None else progress.view)
        except JobsFull:
            raise _too_many_jobs() from None
        handed_over = True
    finally:
        if not handed_over:
            kit_turn.release()
            admissions.release()
    return {"id": job_id, "state": "pending"}


class _KitTurn:
    """The one turn at rebuilding a kit this machine gives at a time, or, for a
    package that is no kit, nothing held."""

    def __init__(self, app: FastAPI | None) -> None:
        self._app = app

    def release(self) -> None:
        """Give the turn back, once."""
        if self._app is not None:
            self._app.state.kit_rebuilding = False
            self._app = None


_NO_KIT = _KitTurn(None)


def _kit_turn(app: FastAPI, package: ClsPackage) -> _KitTurn:
    """The turn at rebuilding a kit, taken for ``package`` where it is one: a closure
    of more than its root. Nothing is held for any other package.

    One kit is rebuilt at a time, whoever sent it. A rebuild holds an admission
    place for as long as the kit's budget and the worker a leaf at a time, so
    with one turn the kits of every caller together hold one of the places and
    one leaf's wait of each build, and the other place is left to packages
    that are no kit. It is also what keeps a kit sent twice at once from being
    built twice: each would find the store without the leaf the other was
    building, and build it too.

    A second kit is refused as busy (503) and not kept waiting: waiting, it
    would hold the other place. The refusal says nothing of whose kit is being
    rebuilt, or which.
    """
    if len(package.closure()) <= 1:
        return _NO_KIT
    if getattr(app.state, "kit_rebuilding", False):
        raise HTTPException(
            status_code=503,
            detail=(
                "This machine is rebuilding a kit, and rebuilds one at a time; send this "
                "one again once that import has finished."
            ),
            headers=_retry_after(),
        )
    # No await between the look and the set, so two kits arriving together
    # cannot each take it.
    app.state.kit_rebuilding = True
    return _KitTurn(app)


@router.get("/import/{job_id}")
async def import_job(
    request: Request,
    response: Response,
    job_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    """What an import started by ``POST /packages/import`` has come to.

    ``state`` is ``pending``; ``done``, with ``result`` the item as it now
    stands in the catalog; or ``refused``, with the ``status`` and ``detail``
    the import would have been answered with had it run in its request, and
    ``retry_after`` where that answer said when asking again may work.

    Readable only by the principal that started it. One that did not, an id
    never issued and one dropped after it settled get the same 404, so this
    route cannot be used to learn whose imports exist.

    Never stored by a cache: the answer changes from one read to the next, and
    it is the caller's own.
    """
    view = import_jobs(request.app).read(principal.key, job_id)
    if view is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "There is no import by that id here. A finished one is kept for a "
                "while, not for good, and none across a restart of this machine: "
                "for an import a restart may have cut off, look for its item in "
                "the catalog."
            ),
            headers=_NOT_STORED,
        )
    response.headers.update(_NOT_STORED)
    return view


# What every answer about an import job carries.
_NOT_STORED = {"Cache-Control": "no-store"}


@router.get("/items")
async def imported_items(
    response: Response, store: ScopedStore = Depends(get_store)
) -> dict[str, Any]:
    """The keys the caller holds in the format-2 store, each with the bytes it counts
    against their quota, and that quota.

    Only the caller's: whether anyone else holds a key, or what else the store
    holds, is never told, so a key cannot be used to learn what someone imported.
    Never stored by a cache: it is the caller's own, and changes with each import.
    """
    held = await store.imported_held()
    response.headers.update(_NOT_STORED)
    return {
        "items": [{"key": key, "bytes": size} for key, size in held.items()],
        "most_items": MOST_HELD_ITEMS_PER_SOURCE,
        "most_bytes": MOST_HELD_BYTES_PER_SOURCE,
    }


@router.delete("/items/{key}", status_code=204)
async def remove_imported_item(
    request: Request, key: str, store: ScopedStore = Depends(get_store)
) -> Response:
    """Let go of the caller's hold on ``key``, and remove its files once nobody holds it.

    A key the caller does not hold is a 404, the same whether someone else holds
    it or nobody does. The catalog item an import opened is its own copy and
    stays: this frees what the store keeps, not what was opened from it. Taken
    under the import gate, so no import can be holding the key it is removing;
    a gate held past :data:`IMPORT_ADMISSION_TIMEOUT` is a busy refusal (503).
    """
    deadline = asyncio.get_running_loop().time() + IMPORT_ADMISSION_TIMEOUT

    async def guarded() -> None:
        async with _turn(request.app.state.import_gate, deadline, None, what="removal"):
            if key not in await store.imported_held():
                raise HTTPException(
                    status_code=404, detail="You hold no imported item by that key."
                )
            await _let_go(store, [key])

    await to_completion(guarded())
    return Response(status_code=204)


def import_jobs(app: FastAPI) -> Jobs:
    """The import jobs of ``app``, made on first use and kept on it as
    ``app.state.import_jobs``, which is where whoever shuts the app down finds
    them to close.

    Made here rather than where the app is built, so building one does not have
    to reach into this optional module. Per app because a job is a task, and a
    task belongs to one loop.
    """
    jobs = getattr(app.state, "import_jobs", None)
    if jobs is None:
        jobs = Jobs(
            max_pending=MAX_IMPORT_JOBS,
            max_per_owner=MAX_IMPORT_JOBS_PER_CALLER,
            max_held=MAX_IMPORT_JOBS_HELD,
            keep_secs=IMPORT_JOB_KEEP_SECS,
            deadline_secs=IMPORT_TURN_SECS,
        )
        app.state.import_jobs = jobs
    return jobs


def _too_many_jobs() -> HTTPException:
    """The busy answer for a registry with no room for another import."""
    return HTTPException(
        status_code=503,
        detail="This machine is running as many imports as it will at once.",
        headers=_retry_after(),
    )


async def _check_unread(store: ScopedStore, package: ClsPackage) -> None:
    """Every refusal of ``package`` that needs none of its code read, made now
    (:func:`~cadless.catalog.importer.check_unread`).

    A pass claims nothing: the job checks it all again inside the import gate,
    where what is loaded cannot change underneath it, and reads the code there.
    """
    already_loaded = set((await store.catalog_item_ids()).values())
    try:
        await _answered(
            check_unread, package, already_loaded=already_loaded, holder=caller_holder(store)
        )
    except CatalogImportConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


async def _check_now(store: ScopedStore, package: ClsPackage, verify: Verifier) -> None:
    """Every refusal of ``package`` that does not need its rebuild, its code gated
    by ``verify``. The caller holds the import gate."""
    already_loaded = set((await store.catalog_item_ids()).values())
    try:
        await _answered(
            check_package,
            package,
            already_loaded=already_loaded,
            verify=verify,
            holder=caller_holder(store),
        )
    except CatalogImportConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


async def _refuse_past_room(app: FastAPI, store: ScopedStore, opening: ClosureOpening) -> None:
    """Refuse a closure past the caller's quota or the store's caps, counted from the
    holds; the caps are the installation's, so read from the store unscoped."""
    await _answered(refuse_past_source_quota, await store.imported_held(), opening.sizes)
    await _answered(refuse_past_store_caps, await app.state.store.imported_totals(), opening.sizes)


async def _let_go(store: ScopedStore, keys: list[str]) -> None:
    """Let go of the caller's holds on ``keys``, and remove each key nobody holds then.

    A key whose files cannot be removed is logged and left for the sweep at the
    next start, which removes what nobody holds.
    """
    for unheld in await store.release_imported(keys):
        try:
            await asyncio.to_thread(remove_stored_item, unheld)
        except OSError:
            logger.exception("could not remove the imported item %s", unheld)


async def _place_closure(
    app: FastAPI,
    store: ScopedStore,
    package: ClsPackage,
    *,
    origin: str,
    expected_digest: str | None,
    recorded: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    turn_deadline: float | None = None,
    closing: asyncio.Event | None = None,
    progress: leafwise.Progress | None = None,
    kit_turn: _KitTurn | None = None,
) -> dict[str, Any]:
    """Keep a format-2 package's items under their keys for the caller, and open its
    root as a catalog item, one import at a time.

    ``kit_turn`` is the turn at rebuilding a kit the caller took for the
    package and gives back (:func:`_kit_turn`); where none is given it is
    taken here, for as long as this runs.

    A kit, a root placing others, is rebuilt before the gate is asked for, a
    leaf at a time (:mod:`cadless.catalog.leafwise`): each leaf goes to the
    solid store under its key, which needs no turn at the catalog, so a rebuild
    of hours keeps no other import or removal waiting, and ``progress`` says
    how far it has come. Its script is not run. What can refuse the package
    without a build -- a taken id, the caller's quota -- is asked before the
    first leaf and again under the gate. The answer then carries ``rebuilt``,
    saying so and what was kept. A root that is one solid has its script run
    under the gate, as a format-1 package's step is.

    ``recorded`` and ``overwrite`` are :func:`place_package`'s, and go to the
    write of the root as they go to a format-1 package's.

    A thin package's items are filled first, from the caller's own holds or a
    registered source, so every check after reads them as carried; nothing is
    fetched for an item the caller holds.

    First, before the gate: the closure read and gated and its root flattened,
    in a confined process (:func:`cadless.catalog.confined.opened`), so no code
    of the package is parsed here before that process has read it within its
    limits; readings take turns of their own. Then under the gate, in order:
    the root's id, which taken is
    refused (409), or where ``overwrite`` is set must be the caller's to
    replace (:func:`_replaceable`), before any hold is recorded or item kept;
    the caller's quota and the store's caps, so nothing is written past either;
    the caller's holds, recorded before any file is written, so no item is kept
    that nobody holds; the items kept (:func:`import_closure`); and the root
    written in as a format-1 package is (:func:`_write_in`). Where either of
    those last two refuses, the holds this import added are let go and the keys
    nobody holds then are removed, so a refused import leaves the caller's
    quota as it was.

    The answer is :func:`_write_in`'s, with the closure's digest, its root key,
    every key it carries, and ``opened_tree``: whether the item loaded is the
    closure's root, its members and interface with it. False where the load
    could not find the stored script to be the closure's, and the item is then
    its one step alone. Never which keys the store held before, which would
    tell the caller what someone else imported.
    """
    if kit_turn is None:
        kit_turn = _kit_turn(app, package)
        try:
            return await _place_closure(
                app,
                store,
                package,
                origin=origin,
                expected_digest=expected_digest,
                recorded=recorded,
                overwrite=overwrite,
                turn_deadline=turn_deadline,
                closing=closing,
                progress=progress,
                kit_turn=kit_turn,
            )
        finally:
            kit_turn.release()
    ledger = ledger_for(store)
    package = await _answered(fill_thin, package, set(await store.imported_held()))

    # Read before the gate is asked for, not under it: readings take their own
    # turns (`confined`), and one that queued behind others while holding the
    # gate would keep a catalogue removal, or another caller's import already
    # read, waiting on code that has nothing to do with either.
    verify = gated_once()
    began = asyncio.get_running_loop().time()
    opening = await to_completion(_answered(opened, package))
    # The opening gated both as it read them, so neither is gated again: the
    # closure's recipes, and the script it wrote, which the flatten held to
    # the gate and the reading to params a version can record. That is all a
    # check of the opening's one step asks.
    verify.gated(package)  # type: ignore[attr-defined]
    verify.gated(opening.package)  # type: ignore[attr-defined]
    kit = await to_completion(
        _kit(app, store, package, opening, overwrite, verify, progress, closing)
    )
    try:
        turn_deadline = _from_now(turn_deadline, began)
        return await to_completion(
            _open_closure(
                app,
                store,
                ledger,
                package,
                opening,
                kit,
                origin=origin,
                recorded=recorded,
                overwrite=overwrite,
                expected_digest=expected_digest,
                verify=verify,
                turn_deadline=turn_deadline,
                closing=closing,
            )
        )
    finally:
        if kit is not None:
            await asyncio.to_thread(shutil.rmtree, kit.directory, ignore_errors=True)


async def _kit(
    app: FastAPI,
    store: ScopedStore,
    package: ClsPackage,
    opening: ClosureOpening,
    overwrite: bool,
    verify: Verifier,
    progress: leafwise.Progress | None,
    closing: asyncio.Event | None,
) -> leafwise.KitBuilt | None:
    """The closure's kit rebuilt leaf by leaf into a directory of its own, which the
    caller removes; ``None`` for a root that is one solid, which has none.

    Answered as a step's rebuild is: a leaf that does not build refuses the
    import (400, or 413 where the budget ran out), and a worker that gave
    nothing is a 503.
    """
    plan = await _answered(importer.kit_plan, package, opening.root)
    if plan is None:
        return None
    # Asked before hours of building, and again under the gate, where each is
    # the one that holds.
    if overwrite:
        await _replaceable(store, opening.package)
    else:
        await _check_now(store, opening.package, verify)
    await _refuse_past_room(app, store, opening)
    try:
        return await importer.rebuilt_kit(
            plan, store=app.state.store, progress=progress, closing=closing
        )
    except CatalogImportError as refusal:
        await _answered(_refuse, refusal)
        raise


def _refuse(refusal: Exception) -> None:
    raise refusal


async def _open_closure(
    app: FastAPI,
    store: ScopedStore,
    ledger: Ledger,
    package: ClsPackage,
    opening: ClosureOpening,
    kit: leafwise.KitBuilt | None,
    *,
    origin: str,
    recorded: Mapping[str, Any] | None,
    overwrite: bool,
    expected_digest: str | None,
    verify: Verifier,
    turn_deadline: float | None,
    closing: asyncio.Event | None,
) -> dict[str, Any]:
    """:func:`_place_closure` from the gate on: the items kept and the root written
    in, its step's files ``kit``'s where the kit was rebuilt leaf by leaf."""

    async def guarded() -> dict[str, Any]:
        async with _turn(app.state.import_gate, turn_deadline, closing):
            # What the root's write would refuse for its id, refused before any
            # item is held or kept: a closure written only to be taken back
            # costs the store a write and the caller a wait for nothing.
            if overwrite:
                await _replaceable(store, opening.package)
            else:
                await _check_now(store, opening.package, verify)
            await _refuse_past_room(app, store, opening)
            totals = await app.state.store.imported_totals()
            added = await store.hold_imported(opening.sizes)
            try:
                await _answered(import_closure, package, stored=totals, verify=verify)
                placed = await _write_in(
                    store,
                    ledger,
                    opening.package,
                    origin,
                    recorded,
                    overwrite,
                    expected_digest,
                    motion=opening.motion,
                    verify=verify,
                    opened=opening.root,
                    rebuild=None if kit is None else kit.rebuild,
                )
            except BaseException:
                await _let_go(store, added)
                raise
            return {
                **placed,
                **({} if kit is None else {"rebuilt": kit.said}),
                "digest": package.canonical_digest,
                "root": opening.root,
                "keys": list(opening.sizes),
                "opened_tree": await _is_root(app, placed["project_id"], opening.root),
            }

    return await guarded()


async def _is_root(app: FastAPI, project_id: int, root: str) -> bool:
    """Whether the catalog item loaded as ``project_id`` is the closure's ``root``."""
    # The installation's store: a catalog item is nobody's own row.
    whole = app.state.store
    project = await whole.get_project(project_id)
    if project is None or project.current_version_id is None:
        return False
    return await whole.catalog_node_of(project.current_version_id) == root


async def place_package(
    request: Request,
    store: ScopedStore,
    payload: bytes | BinaryIO,
    *,
    origin: str,
    recorded: Mapping[str, Any] | None = None,
    expected_digest: str | None,
    overwrite: bool = False,
    closing: bool = False,
) -> dict[str, Any]:
    """Check a package and put it in the catalog, live.

    Where a package came from is the caller's business; what happens to it once
    it is here is not, and it must not be. A second entrance with its own copy
    of these checks would be a second answer to what a package has to satisfy,
    and the one that drifted would be the one nobody was reading.

    ``recorded`` travels alongside ``origin`` and only one entrance has one: the
    ids the source it was fetched from answers for, keyed by that source's
    origin, so a listing can be recognised later as one already here. A package
    handed over directly has none, and passes none. This module never looks
    inside it — the origin that wrote it is the one that reads it back.

    ``overwrite`` is the person's answer about replacing what is here, whether
    it was asked after a refusal from this or before the fetch by a caller that
    could already tell. It is never a default — a fetch that replaced silently
    would throw away whatever its owner had done to their copy — and it is not a
    permission either: what may be removed to make room is decided here, not by
    the caller who set it.

    ``closing`` hands over the payload itself, for the entrance that opened one.
    Whoever closes it has to be whoever finishes with it, and after a cancellation
    that is not the caller: the read runs in a worker thread, so a caller closing
    it on the way out closes a file still being read. The other entrance passes
    bytes that own nothing and leaves this false.

    A format-2 package (a closure by key) is taken as the import route takes
    one: its thin items filled from the caller's holds or the registered
    resolver, refused naming them where there is neither; its items checked and
    kept under their keys, held by the caller ``store`` speaks for, within its
    quota; and its root opened as a catalog item whose one version is the
    closure's flattened script. The answer adds ``root`` and ``keys`` to a
    format-1 answer, and ``digest`` is the format-2 package's. ``store`` must
    be a view for a principal: the holds are that principal's, and so is the
    item placed — only they may replace it later (:func:`_replaceable`).

    Held to the route's bounds on what is in flight: a place among the
    packages arriving (:func:`_admission`, a busy 503 past
    :data:`IMPORT_ADMISSION_TIMEOUT`) for the whole of it, and a turn at the
    import gate waited for no longer than :data:`IMPORT_TURN_SECS`, nor once
    the app begins closing, each a busy 503 with nothing written. Run as a task
    of its own, so a caller that goes away leaves the work to end, and its
    place to be given back, where the work ends.

    ``recorded`` must be a mapping keyed by text whose whole is plain JSON of at
    most :data:`MAX_RECORDED_BYTES`; anything else is a build's bug, refused
    with ``ValueError`` before the package is read.
    """
    try:
        _check_recorded(recorded)
        admissions = await _admission(request, store.principal.key)
    except BaseException:
        if closing:
            payload.close()  # type: ignore[union-attr]
        raise
    app = request.app
    turn_deadline = asyncio.get_running_loop().time() + IMPORT_TURN_SECS
    stopping = import_jobs(app).closing

    async def placing() -> dict[str, Any]:
        try:
            package = await _read(payload, expected_digest=expected_digest, closing=closing)
            place = _place_closure if package.format_version == CLOSURE_FORMAT else _place_read
            return await place(
                app,
                store,
                package,
                origin=origin,
                recorded=recorded,
                expected_digest=expected_digest,
                overwrite=overwrite,
                turn_deadline=turn_deadline,
                closing=stopping,
            )
        finally:
            admissions.release()

    return await to_completion(placing())


def _from_now(deadline: float | None, began: float) -> float | None:
    """``deadline`` put off by the time gone since ``began``, both on the running
    loop's clock: what it bounds is the wait for the import gate, and that wait
    begins once the package's code is read, however long the reading took."""
    if deadline is None:
        return None
    return deadline + (asyncio.get_running_loop().time() - began)


def _check_recorded(recorded: Mapping[str, Any] | None) -> None:
    """Refuse a ``recorded`` that is not a mapping keyed by text whose whole is
    plain JSON of at most :data:`MAX_RECORDED_BYTES`, with ``ValueError``.

    It is written into the item's ``source.json`` and read back by whichever
    origin reader recognises it, so it has to survive that round trip as what
    it was, and it has no business being large.
    """
    if recorded is None:
        return
    if not isinstance(recorded, Mapping) or not all(isinstance(key, str) for key in recorded):
        raise ValueError("recorded must be a mapping keyed by origin keys")
    try:
        written = json.dumps(dict(recorded), allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"recorded must be plain JSON: {exc}") from None
    if len(written.encode("utf-8")) > MAX_RECORDED_BYTES:
        raise ValueError(f"recorded must be at most {MAX_RECORDED_BYTES} bytes as JSON")


async def _read(
    payload: bytes | BinaryIO, *, expected_digest: str | None, closing: bool
) -> ClsPackage:
    """Read a received package, or refuse it as one this machine cannot open.

    Run as a task of its own, so a cancelled caller stops waiting for the read
    rather than closing a file the read is still using: the read is in a worker
    thread, which cancellation does not reach, and closing is left to whoever
    finishes with the file, which after a cancellation is this task.
    """

    async def reading() -> ClsPackage:
        try:
            return await asyncio.to_thread(read_cls, payload, expected_digest=expected_digest)
        except ClsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if closing:
                payload.close()  # type: ignore[union-attr]

    return await to_completion(reading())


async def _place_read(
    app: FastAPI,
    store: ScopedStore,
    package: ClsPackage,
    *,
    origin: str,
    recorded: Mapping[str, Any] | None,
    expected_digest: str | None,
    overwrite: bool,
    turn_deadline: float | None = None,
    closing: asyncio.Event | None = None,
) -> dict[str, Any]:
    """Put a package already read in the catalog, live, one import at a time.

    ``turn_deadline``, a time on the running loop's clock, is when waiting for
    the import gate gives up, with nothing written; ``closing``, once set, gives
    the wait up the same way. Only the wait: once the gate is held the work runs
    to its end, which is the point of holding it in a task.
    """
    ledger = ledger_for(store)

    # Checking whether an id is already here, writing the item out and loading it
    # into the store are three steps with awaits between them, and the checks only
    # read — they claim nothing. Two imports overlapping there both pass, and the
    # second then fails on the directory the first has already put in place: a 500
    # where the honest answer is that something here answers to that name. One at
    # a time makes the checks mean what they say. Only imports wait on this, and
    # only on each other.
    #
    # Run as a task of its own so cancelling this one cannot take the gate away
    # from a write still in progress. `asyncio.to_thread` hands the reading and
    # the writing to threads cancellation does not reach, and an `async with`
    # here would let go at the moment the await was interrupted — leaving the
    # worker on its way to `staging.rename` with the next import already past
    # the checks. Held here, the gate is released by the work finishing rather
    # than by the request going away, and that next import meets a refusal
    # instead of a collision.
    #
    # The read happens before this, outside the gate: it must not make other
    # imports queue behind it — overlapping reads are what the admission limit
    # is for.
    #
    # So is the gating of the steps' code, once, in a confined process: nothing
    # of it is parsed here before that, and the checks under the gate go on the
    # verdict already given.
    verify = gated_once()
    began = asyncio.get_running_loop().time()
    await to_completion(_answered(verify, package))
    turn_deadline = _from_now(turn_deadline, began)

    async def guarded() -> dict[str, Any]:
        async with _turn(app.state.import_gate, turn_deadline, closing):
            return await _write_in(
                store,
                ledger,
                package,
                origin,
                recorded,
                overwrite,
                expected_digest,
                verify=verify,
            )

    return await to_completion(guarded())


def _turn(
    gate: asyncio.Lock,
    deadline: float | None,
    closing: asyncio.Event | None,
    *,
    what: str = "import",
) -> AbstractAsyncContextManager[None]:
    """:func:`backend.gate.turn`, refusing as busy with this route's
    ``Retry-After``."""
    return turn(gate, deadline, closing, what=what, headers=_retry_after())


async def _write_in(
    store: ScopedStore,
    ledger: Ledger,
    package: ClsPackage,
    origin: str,
    recorded: Mapping[str, Any] | None,
    overwrite: bool,
    expected_digest: str | None,
    *,
    motion: bytes | None = None,
    verify: Verifier,
    opened: str | None = None,
    rebuild: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Write the package into the catalog and load it. The caller holds the gate.

    ``rebuild``, given, stands for the build of the package's steps
    (:func:`~cadless.catalog.importer.stage_package`): a kit rebuilt leaf by
    leaf hands over what that left.

    ``opened`` is the root of the closure the caller opened ``package`` from,
    where it did: the load then takes the item to be that root without reading
    the closure again (:func:`~cadless.catalog.loader.load_house`).

    ``verify`` gates the package's code wherever a check asks for it.

    ``motion`` is a closure's opening's own, kept as the item's motion
    (:func:`~cadless.catalog.importer.import_package`).

    Its own function so the gate can be held by a task rather than by the
    request: everything here has to happen or not, and a cancelled request must
    not be able to stop it partway with the checks it passed already stale.
    """
    # What is loaded, not what is on disk, is what decides a takeover — and it
    # is read again before a second placement, because the first thing a
    # replacement does is change it.
    already_loaded = set((await store.catalog_item_ids()).values())
    # Staged in full, rebuild included, before anything here is touched. A
    # replacement removes what is in the way only once the package is loaded in
    # its place: removed first, any refusal of the rebuild or the load would leave
    # the owner with neither the copy they had nor the one they asked for. Without
    # a replacement, a taken id is refused before anything is built, and so is
    # a replacement of something no download may replace.
    if overwrite:
        await _replaceable(store, package)
    try:
        staged = await _answered(
            stage_package,
            package,
            origin=origin,
            recorded=recorded,
            already_loaded=None if overwrite else already_loaded,
            installed_by=store.principal.key,
            holder=caller_holder(store),
            motion=motion,
            verify=verify,
            rebuild=rebuild,
        )
    except CatalogImportConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        placed = await _placed(store, ledger, staged, already_loaded, overwrite)
    finally:
        await asyncio.to_thread(discard_staged, staged)
    imported = placed.imported

    # The catalog reaches the store once, at startup: there is no watcher and
    # no scan loop. An item that only got as far as disk would not be openable
    # until the next restart. Awaited bare, unlike the two calls above: the
    # loader hands its own file work to a worker thread. What it replaces keeps
    # its records until it has loaded: the loader sets a loaded copy of the
    # package's own id aside for as long as the load takes and gives it back
    # if the load stops, and the records of any other id in the way are
    # cleared only after.
    try:
        project_id = await load_house(
            store,
            ledger,
            imported.item_dir,
            reload=bool(placed.replaced),
            wait=MOST_WAIT_AT_THE_GATE,
            opened=opened,
        )
    except BaseException as stopped:
        # The loader takes back the row it made; the files are this import's to
        # take back. Left in place with no row, nothing lists the item, no
        # removal reaches it and no import may take its id again. A discard
        # that fails too is logged rather than raised, so what stopped the
        # load is what the caller is told. What it was placed over goes back
        # where it was, in the place the discard has just freed.
        try:
            await asyncio.to_thread(discard_item_dir, imported.item_dir)
        except Exception:
            logger.exception("could not take back the received files of %s", imported.item_dir.name)
        await _restore(store, ledger, placed)
        # A load that could not have the item's closure read, to find its
        # tree: busy, closing, or this machine's failure. Taken back whole
        # rather than kept without its tree, and answered as a reading is.
        if isinstance(stopped, ReadingBusy):
            raise HTTPException(
                status_code=503, detail=str(stopped), headers=_retry_after()
            ) from stopped
        if isinstance(stopped, ReadingUnsupported):
            raise HTTPException(status_code=501, detail=str(stopped)) from stopped
        if isinstance(stopped, CatalogImportUnavailable):
            raise HTTPException(status_code=500, detail=str(stopped)) from stopped
        raise
    await _clear_replaced(
        store, ledger, [seen for seen in placed.replaced if seen.occupant != imported.manifest.id]
    )
    for moved, _ in placed.aside:
        await asyncio.to_thread(discard_set_aside, moved)
    # The manifest as checked and written, not as it arrived — what the panel is
    # told about should be what the catalog now holds.
    manifest = imported.manifest
    return {
        "id": manifest.id,
        "name": manifest.name or manifest.id,
        "digest": package.canonical_digest,
        # False is not a doubt about the package — it is that nobody offered a
        # value to check it against. Folding the two together would let "we
        # compared this with nothing" reach the panel reading as "verified".
        "digest_confirmed": expected_digest is not None,
        "steps_checked": len(package.steps()),
        "project_id": project_id,
    }


async def _placed(
    store: ScopedStore,
    ledger: Ledger,
    staged: StagedImport,
    already_loaded: set[str],
    overwrite: bool,
) -> _Placed:
    """Put the staged package in place, or, where something is in the way and the
    caller may replace it, make room and place it again.

    What was in the way is moved aside, not removed, and its records are left:
    the caller clears them, and removes it or puts it back once it knows whether
    the package loaded.

    The caller holds the import gate. This does not take it.
    """
    try:
        placed = await _answered(place_staged, staged, already_loaded=already_loaded)
        return _Placed(placed, [], [])
    except CatalogImportConflict as exc:
        if not overwrite:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    # Still inside the gate the caller holds. Removing reaches for the same
    # lock, and it is a plain one, so taking it again here would deadlock the
    # request rather than fail it.
    #
    # The refusal above names the first thing in the way, and there can be more
    # than one. Clearing that one and trying again would meet the next having
    # already taken something away, so what is in the way is counted in full
    # first and removed only if all of it is ours to remove.
    in_the_way = await _replaceable(store, staged.package)
    # Moved aside rather than removed until the new copy is loaded, and its
    # record left for the caller, which clears it just before that load: removed
    # first, a placement or a load that then failed would leave the owner with
    # neither. What is in the way answers to the ids being replaced, so the
    # placement is asked about the store less those.
    aside = await _set_aside(in_the_way)
    try:
        replaced = {seen.occupant for seen in in_the_way}
        already_loaded = set((await store.catalog_item_ids()).values()) - replaced
        try:
            placed = await _answered(place_staged, staged, already_loaded=already_loaded)
        except CatalogImportConflict as still:
            # Everything nameable was moved aside and something answers to the
            # package's name anyway. Not the package's fault, and not something
            # its owner can edit their way out of.
            raise HTTPException(
                status_code=500,
                detail=f"Something is still in the way after replacing: {still}",
            ) from still
    except BaseException:
        await asyncio.to_thread(_put_back, aside)
        raise
    return _Placed(placed, in_the_way, aside)


async def _answered[T](step: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run one step of an import in a thread, with every refusal but a conflict
    answered.

    A conflict is left to travel: it is the only one whose remedy is not the
    caller's to give, because replacing what is in the way is a decision that
    belongs to whoever owns the copy. Everything else is already an answer.
    """
    try:
        # Running the gate over each step, rebuilding each on the worker and
        # writing the item is blocking work, minutes of it, that an event loop
        # must not do inline — the api service is answering other requests, the
        # worker's among them.
        return await asyncio.to_thread(step, *args, **kwargs)
    except CatalogImportConflict:
        raise
    except CatalogImportNoBuilder as exc:
        # Every step is rebuilt on the build worker, and this engine has none or
        # none could take it now. The package may be fine: where the worker was
        # only busy, asking again later can work, and only then is it said so —
        # a 503 with a Retry-After is a busy answer, one a client sends again.
        raise HTTPException(
            status_code=503,
            detail=str(exc),
            headers=_retry_after() if exc.transient else None,
        ) from exc
    except CatalogImportTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except ReadingBusy as exc:
        # Nothing was read: a busy answer, one a client sends again.
        raise HTTPException(status_code=503, detail=str(exc), headers=_retry_after()) from exc
    except ReadingUnsupported as exc:
        # Not something asking again changes, and not a failure of this
        # request: this machine does not read packages' code at all.
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except CatalogImportUnavailable as exc:
        # Not the package's fault and not something its owner can edit their way
        # out of, so it must not be reported in the same breath as one that is.
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except CatalogImportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _replaceable(store: ScopedStore, package: ClsPackage) -> list[Occupation]:
    """Everything standing where the package would go, refused whole if any of
    it is bundled or was placed by another caller.

    Only items that arrived as packages. The bundled catalog ships with the
    image and the deployment mounts it read-only: it is a product asset, not
    somewhere downloads accumulate, and a download that could quietly replace
    part of it would make the shipped content something a remote server decides.
    One bundled item in the way is enough to refuse the whole replacement, with
    nothing removed.
    """
    already_loaded = set((await store.catalog_item_ids()).values())
    # Through `_answered`: finding what the package would displace checks its
    # manifest, and on the replace path that check comes before staging, so a
    # refusal there is answered like any other.
    in_the_way = await _answered(occupants_of, package, already_loaded, holder=caller_holder(store))

    bundled = [seen for seen in in_the_way if seen.is_bundled()]
    if bundled:
        named = ", ".join(repr(seen.occupant) for seen in bundled)
        raise HTTPException(
            status_code=403,
            detail=(
                f"{named} did not arrive here as a package, so it is not "
                "something a download may replace. Nothing was removed."
            ),
        )
    # A received item is its installer's to replace, and nobody else's: the
    # shared catalogue is read by every caller, so a replacement by anyone would
    # let one caller put their code in place of what another installed. Who installed it is never
    # said, so a refusal cannot be used to learn whose an item is. And only in
    # the caller's own catalogue: a shared item that names a principal as its
    # installer (one a start could not give them) is still read by everybody.
    caller = store.principal.key
    mine = received_root(caller_holder(store))
    others = [
        seen
        for seen in in_the_way
        if seen.where is not None
        and (
            not seen.where.is_relative_to(mine)
            or not await asyncio.to_thread(may_change, caller, seen.where)
        )
    ]
    if others:
        named = ", ".join(repr(seen.occupant) for seen in others)
        raise HTTPException(
            status_code=403,
            detail=(
                f"{named} was not placed here by you, so it is not something your "
                "download may replace. Nothing was removed."
            ),
        )
    return in_the_way


async def _set_aside(in_the_way: list[Occupation]) -> list[tuple[Path, Path]]:
    """Move every directory standing where a replacement is about to be placed
    out of the catalog, and return each as (where it went, where it was).

    Counted in full before any of it moves. More than one thing can answer to a
    package's name — an item fetched earlier and a bundled sample sharing an id,
    or two items whose ids fold to the same directory — and the import reports
    only the first it meets. Moving that one and trying again would meet the
    next with the first already gone, which is how someone ends up with neither
    the copy they had nor the one they asked for. What may be moved is
    :func:`_replaceable`'s to say. A directory of ours that no id answers to — a
    manifest this build can no longer read — is moved too: it still occupies
    the place it sits in.

    One that cannot be moved puts back what was, and refuses the replacement.
    """
    aside: list[tuple[Path, Path]] = []
    for seen in in_the_way:
        if seen.where is None or any(seen.where == was for _, was in aside):
            continue
        try:
            moved = await asyncio.to_thread(set_aside, seen.where)
        except OSError as exc:
            await asyncio.to_thread(_put_back, aside)
            raise HTTPException(
                status_code=500, detail=f"Could not remove {seen.occupant!r} to replace it."
            ) from exc
        aside.append((moved, seen.where))
    return aside


def _put_back(aside: list[tuple[Path, Path]]) -> list[Path]:
    """Return what :func:`_set_aside` moved, last first, and say which are back.

    A copy that cannot be returned is kept where no start removes it, and where
    is logged: it may be the only one of its item.
    """
    returned: list[Path] = []
    for moved, was in reversed(aside):
        try:
            put_back(moved, was)
            returned.append(was)
        except OSError:
            # Raised past, the refusal the caller is answering would be lost;
            # the copy is still whole where it was moved to, and that is said.
            logger.exception("could not put back %s", was)
            try:
                kept = keep_unrestored(moved)
            except OSError:
                logger.exception("could not keep it aside either; it is still at %s", moved)
                continue
            logger.error("kept %s at %s, to be put back by hand", was, kept)
    return returned


async def _restore(store: ScopedStore, ledger: Ledger, placed: _Placed) -> None:
    """Put back what a replacement that did not load was placed over.

    Its records were never cleared, so a copy put back is listed as it was, as
    the project it was, with nothing read or loaded again: the caller holds the
    import gate, and a load here would wait for a reading's turn under it. A
    copy that could not be put back has its records cleared instead, since what
    stands in its place is not it: it is kept aside, to be put back by hand.
    A clear that fails is logged rather than raised, so what stopped the
    replacement is what the caller is told.
    """
    returned = await asyncio.to_thread(_put_back, placed.aside)
    for seen in placed.replaced:
        if seen.where is None or seen.where in returned:
            continue
        try:
            await clear_house(store, ledger, seen.occupant, holder=caller_holder(store))
        except Exception:
            logger.exception("could not clear the record of %s, which is not back", seen.occupant)


async def _clear_replaced(store: ScopedStore, ledger: Ledger, in_the_way: list[Occupation]) -> None:
    """Clear the records of the ids a replacement that has loaded answered to,
    besides its own, which its load replaced.

    The caller holds the import gate. This does not take it — `DELETE /catalog`
    does, and reusing that path here would deadlock. A record that cannot be
    cleared is logged, not raised: the replacement is loaded and its files are
    in place, so refusing it now would say an import failed that did not.
    """
    for seen in in_the_way:
        try:
            await clear_house(store, ledger, seen.occupant, holder=caller_holder(store))
        except OSError:
            logger.exception(
                "replaced %r but could not clear its record; a start clears it", seen.occupant
            )


def _require_package_type(header: str) -> None:
    """Refuse a body a browser would post without asking permission first.

    The three types a form can be submitted as — `text/plain`,
    `application/x-www-form-urlencoded`, `multipart/form-data` — are the ones a
    page may send cross-origin with no preflight, so an endpoint that accepts
    one of them accepts a request from any site the user happens to visit. Every
    other write endpoint here takes a JSON body and gets that protection without
    asking; this one reads the body raw, so it has to ask.
    """
    kind = header.split(";", 1)[0].strip().lower()
    if kind not in PACKAGE_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Send the package as application/octet-stream.",
        )


async def _admission(request: Request, owner: str) -> _Place:
    """A place at receiving a package, or a refusal to take this one now.

    Returns the place; whoever ends up holding it releases it, once. A caller
    holds at most one place at a time, across this route and `place_package`
    (a 429 for a second), unless it is this machine's own user.

    Taken before the read rather than after it, which is the whole point. A
    limit reached once the body is here has already let the memory be spent —
    that is what `import_gate` is placed to do, and it is placed there for a
    different reason. A request waiting on this one has not been read from at
    all, so what it occupies is a connection.

    The place is held for the whole import, not only the receiving: the request
    hands it to the import's job, so a place covers the read of the archive,
    the wait on `import_gate` and the write as well. Only the receiving has a
    clock (`IMPORT_BODY_TIMEOUT`); what follows it is bounded by the job's wait
    for its turn and the rebuild's own caps, a number of steps each on a clock
    and a budget for them all, which can hold this place for many minutes.

    The semaphore is made on first use and kept on the app, because a process
    can build more than one app and the tests build one per case. That is not
    the same as being safe across event loops — one of these binds to the first
    loop it ever has to *wait* on, so an app served by two loops could still
    meet that, invisibly until the first time it contends. It is not built in
    the application factory because that imports its routers optionally, and
    reaching back here for the size would quietly make this module required.
    """
    admissions = getattr(request.app.state, "import_admissions", None)
    if admissions is None:
        # No await between the look and the set, so two requests arriving
        # together cannot each make one.
        # Bounded, so a place given back twice is an error rather than one
        # more place than the limit says.
        admissions = asyncio.BoundedSemaphore(MAX_CONCURRENT_IMPORTS)
        request.app.state.import_admissions = admissions
    # One place a caller, so one signed-in caller sending package after package
    # cannot hold every place there is. Not this machine's own user, who is the
    # only caller of a build that hosts nobody else and has nobody to crowd out.
    holders = getattr(request.app.state, "import_place_holders", None)
    if holders is None:
        holders = set()
        request.app.state.import_place_holders = holders
    counted = owner != LOCAL.key
    if counted and owner in holders:
        raise _holding_one()

    if not admissions.locked():
        # Taken without waiting, and asked for separately because `wait_for` is
        # not a way to express "do not wait": with no time left it cancels the
        # acquire before that has had a chance to run, so a deployment setting
        # the wait to zero would refuse every request to an idle machine.
        await admissions.acquire()
    else:
        try:
            await asyncio.wait_for(admissions.acquire(), IMPORT_ADMISSION_TIMEOUT)
        except TimeoutError:
            raise HTTPException(
                status_code=503,
                detail="This machine is already taking as many packages as it will hold at once.",
                headers=_retry_after(),
            ) from None

    # Asked after the wait too: another package of the same caller's may have
    # taken its place while this one waited.
    if owner in holders:
        admissions.release()
        raise _holding_one()
    if counted:
        holders.add(owner)
    return _Place(admissions, holders, owner if counted else None)


class _Place:
    """A place among the packages arriving, held by one caller until released."""

    def __init__(
        self, admissions: asyncio.BoundedSemaphore, holders: set[str], owner: str | None
    ) -> None:
        self._admissions = admissions
        self._holders = holders
        self._owner = owner

    def release(self) -> None:
        """Give the place back, once."""
        self._admissions.release()
        if self._owner is not None:
            self._holders.discard(self._owner)


def _holding_one() -> HTTPException:
    """The answer to a caller asking for a second place while holding one."""
    return HTTPException(
        status_code=429,
        detail=(
            "You are already sending a package to this machine; send this one once "
            "that one has finished."
        ),
        headers=_retry_after(),
    )


def _retry_after() -> dict[str, str]:
    """The header every busy answer of this route carries: ask again after about
    as long as a package waits for a turn here."""
    return {"Retry-After": str(max(1, round(IMPORT_ADMISSION_TIMEOUT)))}


async def _received(request: Request) -> tempfile.SpooledTemporaryFile:
    """The request body, refused while it is still arriving if it is too large.

    Counted as it comes rather than measured once it is here: a limit applied
    after the read has already spent what it was there to protect, and a
    declared ``Content-Length`` is a number the sender chose.

    Written to a file rather than joined into one buffer at the end. Joining
    holds the pieces and the finished thing at the same time, so the moment of
    joining costs twice what arrived — over a route that takes no credentials,
    and with nothing bounding how many bodies are in this state at once. The
    reader takes an open file, so nothing downstream needs the bytes together.

    The caller closes what this returns. The threshold below is what a package
    has to exceed before any of it reaches the disk at all; under it this is an
    in-memory buffer that grows once rather than twice.

    The whole read is on a clock, because the caller holds a place in the
    admission limit for as long as it lasts. Without one, as many connections as
    there are places, sending headers and then trickling — or stopping — hold
    every place there is for as long as they care to, and nothing else may
    import at all. The limit ahead of this is what makes that worth attacking,
    so the two belong together.

    A deadline over the whole body rather than a gap between chunks: a sender
    that answers just before each gap expires never trips an idle timer, and
    holding a place is what it is after.
    """
    # Left to pick its own location on purpose. What that buys, once this has
    # rolled over, is a file created 0600 and unlinked before a byte is written
    # to it: it never has a name for anything else to reach, and the space comes
    # back even if this process dies badly. Passing `dir=` or `delete=False`
    # gives that up — this holds a body nobody signed in to send.
    spool = tempfile.SpooledTemporaryFile(max_size=SPOOL_THRESHOLD_BYTES)
    received = 0
    try:
        async with asyncio.timeout(IMPORT_BODY_TIMEOUT):
            async for chunk in request.stream():
                received += len(chunk)
                if received > MAX_IMPORT_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"A package may not be larger than {MAX_IMPORT_BYTES} bytes.",
                    )
                # Handed to a worker once this has rolled over to disk, where the
                # write is real work that an event loop answering other requests
                # should not be doing inline.
                await asyncio.to_thread(spool.write, chunk)
        # Inside the guard below, not after it: once the body has rolled over
        # this is a real seek, and a filesystem that failed it would otherwise
        # be the one way out of this function that leaves a file behind.
        spool.seek(0)
    except TimeoutError:
        spool.close()
        raise HTTPException(
            status_code=408,
            detail=f"A package must finish arriving within {IMPORT_BODY_TIMEOUT:g} seconds.",
        ) from None
    except BaseException:
        # A refusal here, or a client that goes away mid-body, must not leave a
        # temporary file behind: nothing downstream ever learns this existed.
        spool.close()
        raise
    return spool


def _origin(filename: str) -> str:
    """Where an imported item came from, in the words its provenance records.

    A label, never a path: the directory the item lands in is built from the
    manifest's id, and nothing said here is joined onto anywhere.
    """
    label = label_for(filename)
    return f"the file {label}" if label else "a file on this machine"


def label_for(text: str) -> str:
    """Someone else's text, trimmed to something safe to record and show.

    One definition rather than one per origin: this is the sanitising step, and
    two copies of it are two things to keep in step.
    """
    return _UNPRINTABLE.sub("", text).strip()[:MAX_ORIGIN_LENGTH]
