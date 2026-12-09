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
import logging
import re
import tempfile
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.catalog_state import ledger_for
from backend.deps import get_store
from backend.unstoppable import to_completion
from cadless.catalog.importer import (
    CatalogImportConflict,
    CatalogImportError,
    CatalogImportNoBuilder,
    CatalogImportTooLarge,
    CatalogImportUnavailable,
    ImportResult,
    Occupation,
    StagedImport,
    discard_item_dir,
    discard_set_aside,
    discard_staged,
    keep_unrestored,
    occupants_of,
    place_staged,
    put_back,
    set_aside,
    stage_package,
)
from cadless.catalog.ledger import Ledger
from cadless.catalog.loader import clear_house, load_house
from cadless.catalog.pack import (
    MAX_UNCOMPRESSED_BYTES,
    ClsError,
    ClsPackage,
    read_cls,
)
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
# Two, because this multiplies the largest thing an import does. Reading a
# package that unpacks to the ceiling was measured to peak around 255 MiB, so
# this is what decides whether the route can reach the container's memory limit
# — see the api service in `docker-compose.yml`, which is set against this
# number. Raising it costs more than it looks: the catalog write is serialised
# behind `import_gate` anyway, so what more of these buys is overlapping reads,
# not imports that finish sooner.
MAX_CONCURRENT_IMPORTS = 2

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

# What a package may arrive as. None of these are a type a form can be submitted
# as, which is the point: it is what makes a browser ask permission before
# sending one from another site.
PACKAGE_CONTENT_TYPES = frozenset(
    {"application/octet-stream", "application/zip", "application/x-zip-compressed"}
)


@router.post("/import")
async def import_catalog(
    request: Request,
    filename: str = "",
    expected_digest: str = "",
    store: ScopedStore = Depends(get_store),
) -> dict[str, Any]:
    """Take a `.cls` someone sent, check it, and put it in the catalog.

    No sign-in, deliberately. A package handed over directly — on a drive, over
    a chat — went through no upload gate anywhere, and that is exactly the
    delivery with nothing else in front of it. Asking for an account here
    would turn away the one case this endpoint exists for.

    The body is the package itself rather than a form field: there is one file,
    and a multipart parser is a dependency this project does not carry.
    ``expected_digest`` is what the sender says the package hashes to; it is the
    only thing that notices an edit made after whoever published it let go.
    """
    _require_package_type(request.headers.get("content-type", ""))
    async with _admitted(request):
        # Handed over rather than closed here. This opened it, but it is not the
        # one that finishes with it: the read runs in a worker thread, and a
        # cancelled request reaches its own `finally` while that thread is still
        # going — closing the file out from under a read whose failure then lands
        # in a future nobody is waiting on. `place_package` closes it when the read is
        # done, whether or not anyone is still listening. The other entrance
        # passes bytes that own nothing.
        return await place_package(
            request,
            store,
            await _received(request),
            origin=_origin(filename),
            expected_digest=expected_digest or None,
            closing=True,
        )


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
    # The read is inside the task and outside the gate: it must not still be
    # running when the payload is closed, and it must not make other imports
    # queue behind it — overlapping reads are what the admission limit is for.
    async def guarded() -> dict[str, Any]:
        try:
            package = await asyncio.to_thread(read_cls, payload, expected_digest=expected_digest)
        except ClsError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            if closing:
                # Closed by whoever finished with it, which after a cancellation
                # is this task and not the caller — a request that closed it on
                # its way out would close a file the read is still using.
                payload.close()  # type: ignore[union-attr]
        async with request.app.state.import_gate:
            return await _write_in(
                store, ledger, package, origin, recorded, overwrite, expected_digest
            )

    return await to_completion(guarded())


async def _write_in(
    store: ScopedStore,
    ledger: Ledger,
    package: ClsPackage,
    origin: str,
    recorded: Mapping[str, Any] | None,
    overwrite: bool,
    expected_digest: str | None,
) -> dict[str, Any]:
    """Write the package into the catalog and load it. The caller holds the gate.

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
    # loader hands its own file work to a worker thread. The records of what
    # it replaces are cleared first, since the loader would otherwise read the
    # package's id as already loaded.
    try:
        await _clear_replaced(store, ledger, placed.replaced)
        project_id = await load_house(store, ledger, imported.item_dir)
    except BaseException:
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
        await _restore(store, ledger, placed.aside)
        raise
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
    except CatalogImportUnavailable as exc:
        # Not the package's fault and not something its owner can edit their way
        # out of, so it must not be reported in the same breath as one that is.
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except CatalogImportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _replaceable(store: ScopedStore, package: ClsPackage) -> list[Occupation]:
    """Everything standing where the package would go, refused whole if any of
    it is bundled.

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
    in_the_way = await _answered(occupants_of, package, already_loaded)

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


async def _restore(store: ScopedStore, ledger: Ledger, aside: list[tuple[Path, Path]]) -> None:
    """Put back what a replacement that did not load was placed over, and load it.

    Its records may be cleared by then, and nothing else loads an item before
    the next start: put back without loading, it would be on disk but listed
    nowhere until then. One whose records are still there is skipped by the
    load as already loaded. A load that fails is logged rather than raised, so
    what stopped the replacement is what the caller is told.
    """
    for was in await asyncio.to_thread(_put_back, aside):
        try:
            await load_house(store, ledger, was)
        except Exception:
            logger.exception("put %s back, but could not load it again", was.name)


async def _clear_replaced(store: ScopedStore, ledger: Ledger, in_the_way: list[Occupation]) -> None:
    """Clear the records of the ids a replacement answered to.

    The caller holds the import gate. This does not take it — `DELETE /catalog`
    does, and reusing that path here would deadlock.
    """
    try:
        for seen in in_the_way:
            await clear_house(store, ledger, seen.occupant)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=(
                f"The record of {seen.occupant!r} could not be cleared to replace it, "
                "so the package was not loaded."
            ),
        ) from exc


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


@asynccontextmanager
async def _admitted(request: Request) -> AsyncIterator[None]:
    """A turn at receiving a package, or a refusal to take this one now.

    Taken before the read rather than after it, which is the whole point. A
    limit reached once the body is here has already let the memory be spent —
    that is what `import_gate` is placed to do, and it is placed there for a
    different reason. A request waiting on this one has not been read from at
    all, so what it occupies is a connection.

    The place is held for the whole import, not only the receiving: the caller
    wraps writing to the catalog in this too, so a turn covers the read of the
    archive and the wait on `import_gate` as well. Only the receiving has a
    clock (`IMPORT_BODY_TIMEOUT`); what follows it is bounded by the rebuild's
    own caps, a number of steps each on a clock and a budget for them all,
    which can hold this place for many minutes.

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
        admissions = asyncio.Semaphore(MAX_CONCURRENT_IMPORTS)
        request.app.state.import_admissions = admissions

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

    try:
        yield
    finally:
        admissions.release()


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
