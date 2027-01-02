"""FastAPI application factory.

Mounts the API routers, configures CORS, initialises the persistence Store on
startup (lifespan), auto-loads the bundled catalog, and exposes /health. Routers
are added by the feature issues (projects, generation, versions, artifacts, SSE)
and registered here.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import entry_points

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import cadless
from backend.jobs import UNEXPECTED_FAILURE
from backend.node_jobs import close as close_node_jobs
from backend.solid_tasks import SolidTasks
from backend.turns import INTERRUPTED_NOTE, TurnRegistry
from cadless import slicing
from cadless.config import refuse_file_caps_past_the_limit, settings
from cadless.identity import has_principal_resolver
from cadless.solid_store import SolidStore
from cadless.store import Store, get_store

logger = logging.getLogger(__name__)

#: How long a stopping server waits on the requests in flight before it cancels
#: them, as uvicorn's ``timeout_graceful_shutdown``: the entry point and the image
#: both set it. Without it uvicorn waits on them for as long as they take, and
#: runs the lifespan's shutdown only after: a slice, which no request can cut
#: short, then held a Ctrl-C for up to its clock, and a chat stream held it until
#: its turn ended. Short, because the shutdown then drains the chat turns, and
#: both are meant to fit in the ten seconds a container is commonly given to stop.
GRACEFUL_SHUTDOWN_SECS = 1


def _files_a_version_keeps_without_a_row() -> tuple[str, ...]:
    """Names the sweep must not mistake for litter.

    Read from the modules that own them rather than repeated here: a second copy
    of a filename is a thing to keep in step, and the cost when it drifts is a
    sliced job counted as reclaimable.

    Imported inside the function because a build need not have the printing
    router at all — ``ROUTER_MODULES`` tolerates a missing module, and so does
    this.
    """
    try:
        from backend.routers.printing import GCODE_NAME, job_names
        from cadless.slicing import PART_SUFFIX, PROFILE_SUFFIX
    except ImportError:
        return ()
    # Each job with the fingerprint written beside it; only the one-plate job is
    # sliced in place, so only it can leave a part-file there.
    return (
        GCODE_NAME + PART_SUFFIX,
        *(name + suffix for name in job_names() for suffix in ("", PROFILE_SUFFIX)),
    )


async def _settle_interrupted(store: Store, *, before: str) -> None:
    """Settle the chat replies a stopped or crashed process left ``pending``.

    Without this a reply whose turn died with its process says nothing, forever:
    the page shows the user's message with nothing under it. Never raises, so a
    store it cannot read does not keep the server from starting.
    """
    try:
        settled = await store.settle_interrupted_turns(before=before, note=INTERRUPTED_NOTE)
    except Exception:  # a sweep that fails must never block startup
        logger.exception("could not settle the chat turns an earlier process left pending")
        return
    if settled:
        logger.info("settled %d chat turn(s) an earlier process left pending", len(settled))


async def _report_orphans(store: Store) -> None:
    """Say what the artifact directory is holding that nothing refers to.

    A dry run. It counts and measures and removes nothing, because the rule
    that decides what an orphan is has never run anywhere but a test, and its
    mistakes are not recoverable. Whether a later start should delete is a
    decision to take on what these reports say, not ahead of them.

    Startup is a convenient moment rather than a safe one, and the difference
    matters to whoever reads this next. It is **not** true that nothing is in
    flight: more than one api process can share the data volume, and another
    can be copying a build's files into its run directory while this one boots. What
    makes staging safe is the grace window, not the timing — so lowering the
    grace on the strength of "it runs at startup" would break it.

    Runs before the catalog autoload, which means an item about to be reloaded
    is still counted; the number is a ceiling on what could be reclaimed rather
    than a promise about what would be.
    """
    if settings.sweep_on_start == "off":
        return
    try:
        orphans = await store.sweep_orphans(
            dry_run=True, keep_names=_files_a_version_keeps_without_a_row()
        )
    except Exception:
        # Logged rather than swallowed, and never raised: this is a report, and
        # a report that cannot be produced is not a reason to refuse to serve.
        logger.exception("artifact sweep: could not measure the artifact directory")
        return

    if not orphans:
        logger.info("artifact sweep: nothing unreferenced")
        return
    held = 0
    for path in orphans:
        # One file going while we add up is ordinary while builds are filed, and
        # must cost the byte total rather than the whole report: a count with a
        # partial size still tells the reader what they came for.
        with contextlib.suppress(OSError):
            held += os.path.getsize(path)
    logger.info(
        "artifact sweep: %d unreferenced file(s) holding %.1f MB. Nothing was deleted.",
        len(orphans),
        held / 1_048_576,
    )


async def _settle_copies(store: Store) -> None:
    """Settle the versions an earlier release copied before copies were marked.

    Before the catalog autoload, which may replace the rows their lineage names,
    and after the ledger's project mapping is copied onto the rows: an item a
    database from before that column records only in the ledger would otherwise
    read as a person's own project, and its copies be settled as theirs for good.
    Where the ledger cannot be read and the database records no item, nothing is
    settled at that start; the autoload says what that costs. Logged and never raised: a
    version left unsettled reads as unverified, which costs a rerun, not the
    service.
    """
    from backend.catalog_state import ledger_for
    from cadless.catalog.holders import SHARED
    from cadless.catalog.importer import preview_items
    from cadless.catalog.ledger import LedgerUnreadable
    from cadless.catalog.loader import backfill_catalog_item_ids

    try:
        try:
            await backfill_catalog_item_ids(store, ledger_for(store))
        except LedgerUnreadable:
            if not await store.catalog_item_ids():
                logger.warning(
                    "left the versions earlier releases copied unsettled: the catalog "
                    "ledger cannot be read, so which projects are items is not known"
                )
                return
        marked = await store.settle_copies(partial(preview_items, holder=SHARED))
    except Exception:  # left unsettled, so read as unverified
        logger.exception("could not settle the versions earlier releases copied")
        return
    if marked:
        logger.warning(
            "%d version(s) an earlier release copied from an item no rebuild vouches "
            "for are shown only as previews until each is run again",
            marked,
        )


async def _settle_scales(store: Store) -> None:
    """Record the scale of each version written before scales were recorded, while
    the line it is told by is there to follow.

    After the copies are settled, which copies the ledger's item mapping onto the
    rows, and before the catalog autoload, which may replace the rows a line names.
    Logged and never raised: a scale left unrecorded costs the edit that needs it,
    not the service.
    """
    from backend.catalog_state import settle_scales

    try:
        recorded = await settle_scales(store, await store.list_projects())
    except Exception:  # left unrecorded, as every one was before
        logger.exception("could not record the scale of the versions earlier releases wrote")
        return
    if recorded:
        logger.info("recorded the scale %d version(s) are built at", recorded)


async def _remove_import_leftovers() -> None:
    """Delete what imports cut short by an earlier process left in their staging.

    Nothing else would: staging is outside every root anything scans, and what an
    import leaves there is a rebuild of a whole package. Never raises, so a data
    directory it cannot sweep does not keep the server from starting.
    """
    from cadless.catalog.importer import remove_import_leftovers

    try:
        removed = await asyncio.to_thread(remove_import_leftovers)
    except Exception:  # a sweep that fails must never block startup
        logger.exception("could not remove what interrupted catalog imports left")
        return
    if removed:
        logger.info("removed %d leftover(s) of interrupted catalog imports", len(removed))


async def _remove_unheld_imported_items(store: Store) -> None:
    """Remove the format-2 store's items nobody holds.

    An import records its holds before it keeps any item and lets go of them when
    it is refused, so an item nobody holds is what a process stopped in between
    left. Never raises, so a store it cannot sweep does not keep the server from
    starting.
    """
    from cadless.catalog.importer import remove_unheld_items

    try:
        removed = await asyncio.to_thread(remove_unheld_items, await store.imported_keys())
    except Exception:  # a sweep that fails must never block startup
        logger.exception("could not remove the imported items nobody holds")
        return
    if removed:
        logger.info("removed %d imported item(s) nobody holds", len(removed))


async def _remove_plate_leftovers(store: Store) -> None:
    """Delete the scratch directories slices of plates cut short by an earlier
    process left in version directories.

    Each is the plates' 3MF files and jobs never put in place: nothing reads
    them, and only a slice running now could, which is why only those older
    than a slice of plates can take are removed. Never raises, so a data
    directory it cannot sweep does not keep the server from starting.
    """
    try:
        from backend.routers.printing import PLATES_DEADLINE_SECS, remove_plate_leftovers
    except ImportError:
        return
    try:
        removed = await asyncio.to_thread(
            remove_plate_leftovers, str(store.artifacts_dir), 2 * PLATES_DEADLINE_SECS
        )
    except Exception:  # a sweep that fails must never block startup
        logger.exception("could not remove what interrupted slices of plates left")
        return
    if removed:
        logger.info("removed %d leftover(s) of interrupted slices of plates", len(removed))


async def _sweep_solid_store() -> None:
    """Remove what a put or a retirement of the solid store left when it was cut short.

    Logged and never raised: residue costs space, which is not a reason to
    refuse to serve.
    """
    try:
        removed = await asyncio.to_thread(
            SolidStore.for_settings().sweep, grace=settings.solid_store_grace_secs
        )
    except Exception:
        logger.exception("solid store sweep: could not sweep")
        return
    if removed:
        logger.info("solid store sweep: removed %d left-over entries", len(removed))


async def _autoload_catalog(store: Store) -> None:
    """Load every registered domain's catalog into the store.

    The tool ships sample parts so it works before any API key is entered, but a
    catalog item is surfaced only once it has been loaded into the store. Running
    this at startup makes the bundled catalog present on first boot. It is
    idempotent (``load_house`` skips items the db already records) and non-fatal (a
    single broken item must not stop the app from booting). It is a no-op when
    the roots hold no domain directories, so environments without a catalog
    (most tests) are unaffected.

    Two kinds of root, not one. Bundled items ship with the image and the
    deployment mounts them read-only, so what a user receives is written under
    the data directory instead: the shared catalogue's root, and each
    principal's own — and this is the only thing that reads any of them off
    disk. A root left out here is a root whose items vanish at the next restart.
    """
    from backend.catalog_state import ledger_for
    from cadless.catalog.domains import all_domains
    from cadless.catalog.holders import holder_roots
    from cadless.catalog.importer import imported_domain_dir
    from cadless.catalog.ledger import LedgerUnreadable
    from cadless.catalog.loader import (
        backfill_catalog_item_ids,
        load_all,
        move_received_to_holders,
        settle_set_aside,
    )

    ledger = ledger_for(store)
    # First: a process stopped while it replaced a loaded item left that
    # item's project set aside, and the loads below go on what is loaded.
    await settle_set_aside(store, ledger)
    # Databases loaded before ``projects.catalog_item_id`` existed keep the mapping
    # only in the ledger, so copy it onto the rows before anything serves a request:
    # until that happens their catalog items read as ordinary editable projects.
    try:
        await backfill_catalog_item_ids(store, ledger)
    except LedgerUnreadable:
        logger.exception("catalog ledger unreadable")
        # Keep the unusable file as evidence, out of the way of the writes that
        # follow.
        ledger.quarantine()
        if await store.catalog_item_ids():
            # The db records which projects are catalog items, so their read-only
            # marks are intact and all that was lost is the detail the catalog
            # panel shows. Carry on: loading skips what the db already has, and
            # `catalog reload --all` rewrites details. Named as the CLI spells it
            # — `reload` is its own command, so the `load --reload` this used to
            # advise is one argparse refuses.
            logger.warning("carrying on: the db records which projects are catalog items")
        # Where it does not -- a database from before the column, whose only
        # record of the mapping was the file just set aside, or one that never
        # loaded an item -- loading finds the project each item was loaded as,
        # as every start does, rather than adding a second beside it.
    # Before the loads, which load each holder's items from its own root.
    try:
        given = await move_received_to_holders(store, ledger)
    except Exception:  # left shared, as they were, and tried again at the next start
        logger.exception("could not give principals the items placed for them")
    else:
        if given:
            logger.info("gave %d received item(s) to the principals who placed them", len(given))
    holders = [holder for holder, _ in await asyncio.to_thread(lambda: list(holder_roots()))]
    for domain in all_domains():
        # An earlier load is taken from the catalog the app ships, and never for
        # an item received: a person's own project, published and imported back,
        # is shaped exactly as a load of its package, and taking it would hand
        # their project to the build. A received item loaded before catalog items
        # were marked is loaded beside that load instead, which leaves it editable.
        for catalog_dir, adopt_earlier in (
            (settings.domain_catalog_dir(domain.key), True),
            *((imported_domain_dir(domain.key, holder=holder), False) for holder in holders),
        ):
            if not catalog_dir.is_dir():
                continue
            # Read only where an earlier load can be taken: one read of every
            # marked item for each principal's root would make a start's cost
            # grow with the principals times the catalogue.
            marked = await store.catalog_item_ids() if adopt_earlier else {}
            try:
                # `load_all` already carries on past an item it cannot read, so
                # what this catch is left with is a root that cannot be walked at
                # all. Between them, a broken item takes neither its neighbours
                # nor the other root's items with it. Every start finds the
                # project an earlier release loaded a shipped item as, not only the
                # one that set an unreadable ledger aside: an item that start
                # could not read, or refused, would otherwise be loaded a second
                # time by the next.
                loaded = await load_all(store, ledger, catalog_dir, adopt_earlier=adopt_earlier)
            except Exception:  # a bad catalog item must never block startup
                logger.exception("catalog autoload failed for %s", catalog_dir)
                continue
            fresh = [hid for hid, pid in loaded.items() if pid is not None]
            if fresh:
                logger.info("autoloaded %d catalog item(s) from %s", len(fresh), catalog_dir)
            if not adopt_earlier:
                continue
            taken = sorted(
                item
                for pid, item in (await store.catalog_item_ids()).items()
                if pid not in marked and pid not in loaded.values()
            )
            if taken:
                logger.warning(
                    "marked %d catalog item(s) of %s as the projects an earlier release "
                    "loaded them as: %s. `python -m cadless.catalog reload --part <id> "
                    "--catalog-dir %s` restores one's catalog details by building it "
                    "again, after which a copy made of it no longer names it",
                    len(taken),
                    catalog_dir,
                    ", ".join(map(repr, taken)),
                    catalog_dir,
                )


#: The engine's own loggers, by the package each one's name starts with.
_OWN_LOGGERS = ("backend", "cadless")


def _while_the_root_has_no_handler(record: logging.LogRecord) -> bool:
    """Whether nothing is set up on the root logger to print ``record`` instead."""
    return not logging.getLogger().handlers


def _print_own_lines() -> None:
    """Print the engine's own INFO lines, where nothing else was set up to.

    Under uvicorn's own logging, uvicorn's loggers print and the root is left at
    Python's default, which drops everything under WARNING: the reports the
    start-up makes, such as the artifact sweep's, among it. Opening the root at
    INFO would print every library's INFO lines too, and an HTTP client says
    each request it makes there. So only the engine's own loggers get a handler.

    A root that has a handler was set up by whoever runs the API, with a log
    config of their own, and is left to them; so is a logger an earlier start of
    the app in the same process gave one. The handler stands down, too, whenever
    the root has gained one since -- a library can set logging up when it is
    first imported -- because a record goes on to the root's handler as well,
    and printed here too it would print twice.
    """
    if logging.getLogger().handlers:
        return
    handler = logging.StreamHandler()
    handler.addFilter(_while_the_root_has_no_handler)
    handler.setFormatter(logging.Formatter("%(levelname)s:  %(name)s: %(message)s"))
    for name in _OWN_LOGGERS:
        own = logging.getLogger(name)
        if not own.handlers:
            own.setLevel(logging.INFO)
            own.addHandler(handler)


def _warn_if_unconfined() -> None:
    """Say so where builds go to a worker but staging was left under the data directory.

    Builds still work there, which is why nothing refuses it: a worker that was
    given the data directory before staging existed keeps running every build,
    and keeps reaching the database, the stored artifacts and the settings.
    """
    if settings.worker_url and settings.worker_staging_dir is None:
        logger.warning(
            "CADLESS_WORKER_STAGING_DIR is unset, so staging sits under the data "
            "directory: a worker that mounts the data directory is not confined to "
            "staging. Set it, and give the worker that directory alone."
        )


def create_app(store: Store | None = None) -> FastAPI:
    store = store or get_store()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # First, so that what the rest of the start-up says is printed.
        _print_own_lines()
        # A parse warns of each doubtful escape it meets, a line of standard
        # error for each, and a caller's code can hold one a line: megabytes of
        # log for each megabyte of code read. Nothing this process parses is
        # its own to fix.
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        # Before anything is done that a slice or a build would then fail on.
        # The build cap is this process's to apply only where it runs builds.
        refuse_file_caps_past_the_limit(
            settings,
            "slicer_max_bytes",
            *(() if settings.worker_url else ("worker_file_max_bytes",)),
        )
        # Taken before anything can start a turn, so every reply older than this
        # belongs to a process that has gone.
        started = datetime.now(UTC).isoformat()
        await store.init()
        _warn_if_unconfined()
        if settings.settle_interrupted_on_start:
            await _settle_interrupted(store, before=started)
        await _settle_copies(store)
        await _settle_scales(store)
        await _report_orphans(store)
        await _remove_import_leftovers()
        await _remove_unheld_imported_items(store)
        await _remove_plate_leftovers(store)
        await _sweep_solid_store()
        app.state.solid_tasks.collect_every(
            settings.solid_store_grace_secs, settings.solid_store_unheld_max_bytes
        )
        # Here, as the catalog's loader is: reading code is no part of
        # building an app. A process that served before closed its readings
        # as it stopped.
        from cadless.catalog import confined  # noqa: PLC0415

        confined.reopen()
        await _autoload_catalog(store)
        yield
        # First: a slicer is reached by nothing else once the server is going,
        # and its thread is waited on before the process exits.
        slicing.end_running()
        # Made by the packages router on first use, so only if it served an
        # import. Told before the turns drain, so a job still waiting for the
        # import gate does not take its turn during the drain and start a
        # rebuild the shutdown then has to wait for: it is refused. One past the
        # gate is not stopped by this: it waits for its write to end, which is
        # what the gate's task is for.
        import_jobs = getattr(app.state, "import_jobs", None)
        if import_jobs is not None:
            import_jobs.begin_closing()
        # A change to a tree that outlasted its request is a job as well, made
        # by the nodes router on first use: none starts from here on.
        node_jobs = getattr(app.state, "node_jobs", None)
        if node_jobs is not None:
            node_jobs.begin_closing()
        # With it: a job's reading of a package's or a tree's code waits up to
        # half an hour for its turn and runs for as long, in a thread nothing
        # here can cancel. Each is told the machine is closing, the ones
        # running are killed, and their callers answer busy with nothing written.
        confined.close()
        await app.state.turns.drain(settings.chat_shutdown_grace_secs)
        if import_jobs is not None:
            await import_jobs.close()
        # Each change still running is waited for a while: one that has begun
        # to write its version is a few writes from done, and one that has not
        # was told to stop above and writes nothing. What is still running
        # after the wait is cancelled where it stands.
        if node_jobs is not None:
            await close_node_jobs(node_jobs)
        # After the turns: a turn that ends while they drain can still save a
        # version, and start keeping its solid.
        await app.state.solid_tasks.close()

    app = FastAPI(
        title="Cadless",
        version=cadless.__version__,
        lifespan=lifespan,
        root_path=settings.root_path,
    )
    app.state.store = store
    # One catalog import at a time — the packages router says why. It hangs
    # off the app rather than living in that module because an `asyncio.Lock`
    # binds itself to the first event loop that contends on it, and a process
    # can build more than one app: the tests build one per case.
    app.state.import_gate = asyncio.Lock()
    # One slice at a time, for the same reason as the gate above: the slicer is
    # a large C++ parser run over a mesh this project treats as untrusted, and
    # it runs in this container rather than behind the execution sandbox. A
    # per-process CPU rlimit does not stop N of them arriving at once.
    app.state.slice_gate = asyncio.Lock()
    # Set while a print of several plates holds the gate, so a slice waiting
    # behind one is told to come back rather than left waiting for every plate.
    app.state.slicing_plates = False
    # The chat turns running in this process. Held by the app rather than by the
    # response that started each one, so a client that goes away cannot end a turn;
    # per app for the same reason as the gates above, since a task belongs to a loop.
    app.state.turns = TurnRegistry()
    # The solid store's work done once a route has answered: per app, as the
    # turns are, and held by the app for the same reason.
    app.state.solid_tasks = SolidTasks(store)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        # Whatever arrives here was not something a route knew how to describe,
        # so its text was written for us rather than for whoever asked — and
        # `OSError` writes the filename it failed on into it. Some of what this
        # app serves asks nobody to sign in, so that text is public. What it
        # actually was goes to the log, which is where it is any use.
        #
        # A parse error reached here the same way, from a file beside the database
        # rather than from anything the caller sent: every project route consulted
        # the catalog ledger, so one truncated copy of it answered
        # `Unterminated string starting at: line 1 column 29` to requests that had
        # nothing to do with the catalog. That route is closed, and this is what
        # kept its message from being the response even while it was open.
        logger.exception("unhandled error serving %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "detail": UNEXPECTED_FAILURE},
        )

    _register_routers(app)
    _require_identity_if_asked()
    return app


class IdentityUnavailable(RuntimeError):
    """A build declared identity mandatory and nothing can supply it."""


def _require_identity_if_asked() -> None:
    """Refuse to boot a hosted build that cannot say who is asking.

    This exists because of how the line above behaves. `_register_routers`
    contains an add-on's failure on purpose — one broken extra must not take the
    app down with it — and for a router that is right: the build loses those
    routes and goes on serving the rest. For identity it is the wrong shape
    entirely. An add-on that failed to register its resolver leaves the engine
    with its own default, which answers "the one local user" to everybody, and
    the result is not a missing feature but every principal reading every other
    principal's work, logged once and then served normally for as long as the
    process runs.

    So a deployment says, at launch, that identity is not optional here. Then a
    resolver that is absent is a refusal rather than a downgrade. Off by default,
    because the tool on one person's machine has no resolver and does not want
    one, and that build must keep starting with nothing configured.
    """
    if not settings.require_identity:
        return
    if has_principal_resolver():
        return
    raise IdentityUnavailable(
        "CADLESS_REQUIRE_IDENTITY is set but no principal resolver is registered. "
        "A build that hosts more than one person must install one; refusing to "
        "start rather than serving every principal's work to everybody."
    )


ROUTER_MODULES = (
    "projects",
    "generation",
    "versions",
    "nodes",
    "artifacts",
    "previews",
    "messages",
    "chat",
    "revert",
    "catalog",
    "settings",
    "packages",
    "printing",
    "scene",
    "items",
)

# Where a distribution installed beside this one says it has a router to add.
# The tuple above can only name a module inside this tree, so it is no way in
# for a router that ships separately — and a build that adds one should not have
# to edit this file to be allowed to.
ROUTER_ENTRY_POINT_GROUP = "cadless.routers"


def _register_routers(app: FastAPI) -> None:
    """Include feature routers. Each is optional so partial builds still boot."""
    for module in ROUTER_MODULES:
        try:
            mod = __import__(f"backend.routers.{module}", fromlist=["router"])
            app.include_router(mod.router)
        except ImportError:
            pass
    for entry in entry_points(group=ROUTER_ENTRY_POINT_GROUP):
        try:
            app.include_router(_contained(entry.load(), entry.value))
        except Exception:
            # Not the same silence as the loop above. A module missing from this
            # tree is the ordinary shape of a partial build; a distribution that
            # advertised a router and then could not produce one is a broken
            # install. Booting anyway is still right — one bad add-on must not
            # stop the app — but saying nothing would leave it looking like a
            # build that simply never had those routes.
            logger.exception("could not load the router advertised as %s", entry.value)


def _contained(router: APIRouter, named: str) -> APIRouter:
    """The same router, with its startup work unable to stop the app.

    The `try` above covers `load()` and nothing after it. `include_router`
    *merges* an included router's lifespan into the app's, so an add-on that
    raises while starting up raises out of the app's own lifespan instead —
    measured: `/health` never answers, and a liveness probe fails on a build
    whose only fault was one broken add-on. That is the opposite of what a seam
    for optional routers is for, so the containment is here rather than in the
    contract each add-on is trusted to keep.

    Shutdown is contained on the same rule. A router that will not close cleanly
    is not a reason to fail the process on its way out.
    """
    inner = router.lifespan_context

    @asynccontextmanager
    async def contained(app: FastAPI) -> AsyncIterator[None]:
        started = inner(app)
        try:
            await started.__aenter__()
        except Exception:
            logger.exception("the router advertised as %s failed to start", named)
            started = None
        try:
            yield
        finally:
            if started is not None:
                try:
                    await started.__aexit__(None, None, None)
                except Exception:
                    logger.exception("the router advertised as %s failed to shut down", named)

    router.lifespan_context = contained
    return router
