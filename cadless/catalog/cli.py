"""Catalog command-line interface.

``python -m cadless.catalog <command>``. Run ``--help`` for the current verb
list and their flags; ``--house`` and ``--part`` are interchangeable id
selectors.

Every verb here reads catalog content and writes only to the live database,
except ``import``, which takes a `.cls` into this machine's shared catalog as
the app's import route does (format 2 kept by key and its root opened as one
item), held by this machine's own principal, and ``remove``, which takes a
received item of the shared catalog off this machine. Neither takes the app's
import gate: run them with the app stopped, or with no import arriving
through it. What a principal of a build serving several people received is in
their own catalog, and neither reaches it.
Authoring — turning source material into catalog items — is not part of this
tool; it runs in a private pipeline. See ``README.md`` beside this file.

``toolchain`` reads neither: it prints what this installation keys a leaf by,
and with ``--expect`` says where that is not what a release published.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
import time
from pathlib import Path

from cadless.catalog import importer
from cadless.catalog.confined import opened
from cadless.catalog.holders import SHARED
from cadless.catalog.importer import (
    CatalogImportError,
    discard_item_dir,
    fill_thin,
    import_closure,
    import_package,
    refuse_past_source_quota,
    refuse_past_store_caps,
    remove_stored_item,
    scan_startup_catalog,
)
from cadless.catalog.ledger import Ledger, default_ledger
from cadless.catalog.loader import (
    clear_all,
    clear_house,
    list_state,
    load_house,
    remove_imported_house,
)
from cadless.catalog.manifest import discover_houses, load_manifest, openable
from cadless.catalog.pack import CLOSURE_FORMAT, ClsError, read_cls
from cadless.config import settings
from cadless.identity import LOCAL
from cadless.item_key import ItemKeyError
from cadless.scoped_store import system_view
from cadless.store import Store
from cadless.toolchain_report import (
    ReportUnreadable,
    differences,
    expected,
    report,
    shown,
    written,
)

# Catalog content lives under settings.catalog_root (outside the repo, bind-mounted
# into docker). This is the default for the CLI verbs.
DEFAULT_CATALOG_DIR = str(settings.house_catalog_dir)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cadless.catalog", description="Load and inspect catalog items"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    # ``--part`` is a domain-neutral alias for ``--house`` (the catalog is
    # domain-agnostic; mechanical parts read better as "parts"). Both select the
    # same id and may be combined.
    for name in ("load", "reload"):
        sp = sub.add_parser(name)
        sp.add_argument("--house", action="append", default=None)
        sp.add_argument("--part", action="append", default=None)
        sp.add_argument("--all", action="store_true")
        sp.add_argument("--catalog-dir", default=DEFAULT_CATALOG_DIR)
    cp = sub.add_parser("clear")
    cp.add_argument("--house", action="append", default=None)
    cp.add_argument("--part", action="append", default=None)
    cp.add_argument("--all", action="store_true")
    ip = sub.add_parser("import")
    ip.add_argument("file", help="the .cls to import")
    ip.add_argument("--digest", default="", help="the digest it was published under")
    rp = sub.add_parser(
        "remove", help="take a received item of the shared catalog off this machine"
    )
    rp.add_argument("--id", dest="item_id", required=True, help="the item's catalog id")
    lp = sub.add_parser("list")
    lp.add_argument("--catalog-dir", default=DEFAULT_CATALOG_DIR)
    tp = sub.add_parser("toolchain", help="print what this installation keys a leaf by, as JSON")
    tp.add_argument(
        "--expect",
        default=None,
        metavar="FILE-OR-URL",
        help="a release's cadless-<version>-toolchain.json: exit 1 where this differs from it",
    )
    return parser


def _explicit_ids(args: argparse.Namespace) -> list[str]:
    """Ids passed via --house and/or --part (domain-neutral alias), merged."""
    return list(args.house or []) + list(getattr(args, "part", None) or [])


def _selected_houses(args: argparse.Namespace, catalog_dir: str) -> list[str] | None:
    """Catalog ids from --all or --house/--part, or None if none was given."""
    if getattr(args, "all", False):
        return discover_houses(catalog_dir)
    ids = _explicit_ids(args)
    return ids or None


async def _run_load(
    args: argparse.Namespace, store: Store, ledger: Ledger, catalog_dir: str
) -> int:
    houses = _selected_houses(args, catalog_dir)
    if houses is None:
        print("error: specify --all or --house/--part ID")
        return 2
    await store.init()
    reload = args.command == "reload"
    # Load time is measured per item + total (#23) so bulk-catalog load cost
    # into the api container is observable instead of anecdotal.
    total = time.perf_counter()
    loaded = 0
    refused = 0
    for hid in houses:
        started = time.perf_counter()
        # A manifest refused costs only its own item: an item can arrive from
        # outside, and the rest of the catalog must still load. Read here first
        # because a refusal is raised before anything is written, so the item is
        # neither loaded nor cleared. Any failure past it stops the run as it
        # always has: under `reload` an item is cleared before it is loaded
        # again, so carrying on past a failure every item meets -- a full disk,
        # a ledger it cannot lock -- would clear the whole catalog.
        try:
            openable(await asyncio.to_thread(load_manifest, Path(catalog_dir) / hid))
        except (ValueError, OSError, RecursionError) as exc:
            refused += 1
            print(f"{hid}: refused: {exc}")
            continue
        pid = await load_house(store, ledger, Path(catalog_dir) / hid, reload=reload)
        elapsed = time.perf_counter() - started
        if pid:
            loaded += 1
            print(f"{hid}: loaded pid={pid} ({elapsed:.2f}s)")
        else:
            print(f"{hid}: already loaded (skipped)")
    print(
        f"total: {loaded}/{len(houses)} item(s) loaded, {refused} refused,"
        f" in {time.perf_counter() - total:.2f}s"
    )
    return 1 if refused else 0


async def _run_clear(args: argparse.Namespace, store: Store, ledger: Ledger) -> int:
    if args.all:
        print(f"cleared: {await clear_all(store, ledger)}")
        return 0
    ids = _explicit_ids(args)
    if not ids:
        print("error: specify --all or --house/--part ID")
        return 2
    for hid in ids:
        ok = await clear_house(store, ledger, hid, holder=SHARED)
        print(f"{hid}: {'cleared' if ok else 'not loaded'}")
    return 0


async def _run_remove(args: argparse.Namespace, store: Store, ledger: Ledger) -> int:
    """Take a received item of the shared catalog off this machine: its files, its
    project and its ledger entry, as the app's removal takes one.

    Whoever placed it, recorded or not. The app lets only whoever placed an item
    remove it, and on a build serving several people an item that names nobody,
    or names someone gone, is removed by nobody there; this machine's own user
    is who is left. A bundled item is refused, as the app refuses it: it would
    be back at the next start. So is an id no received item of the shared
    catalog has, with nothing removed either way.
    """
    await store.init()
    item_id = args.item_id
    if await remove_imported_house(store, ledger, item_id, holder=SHARED):
        print(f"{item_id}: removed")
        return 0
    if (await asyncio.to_thread(scan_startup_catalog)).claims(item_id):
        print(
            f"{item_id}: refused: it is in the catalog this app loads at startup, "
            "so removing it would not outlast the next start"
        )
    else:
        print(f"{item_id}: refused: no received item of the shared catalog has this id")
    return 1


async def _run_import(args: argparse.Namespace, store: Store, ledger: Ledger) -> int:
    """Import one `.cls`; a format-2 package's items are held by this machine's principal.

    A closure is read, gated and flattened in a confined process
    (:func:`cadless.catalog.confined.opened`), held to the quota and the store's
    caps, its holds recorded before any item is kept, its items kept, and its
    root imported as the format-1 package that opens it. Whatever stops it after
    that, a refusal or anything else, takes back what it wrote: the item placed
    in the catalog where its load fails, and the holds it added, with the items
    nobody holds then.
    """
    await store.init()
    path = Path(args.file)
    added: list[str] = []
    placed: Path | None = None
    motion: bytes | None = None
    kit = None
    try:
        with path.open("rb") as fp:
            package = read_cls(fp, expected_digest=args.digest or None)
        if package.format_version == CLOSURE_FORMAT:
            package = fill_thin(package, set(await store.imported_held(owner=LOCAL.key)))
            opening = opened(package)
            refuse_past_source_quota(await store.imported_held(owner=LOCAL.key), opening.sizes)
            totals = await store.imported_totals()
            refuse_past_store_caps(totals, opening.sizes)
            added = await store.hold_imported(opening.sizes, owner=LOCAL.key)
            import_closure(package, stored=totals)
            # Leaf by leaf, as an import over the API rebuilds a kit: each leaf
            # in a process of its own, kept as it is built, so a kit past what
            # one run of its script can build is imported here too.
            plan = await asyncio.to_thread(importer.kit_plan, package, opening.root)
            if plan is not None:
                kit = await importer.rebuilt_kit(plan, store=store)
            package, motion = opening.package, opening.motion
        # The shared catalog's, which this places into: another holder's item of
        # an id is not in its way.
        already = set((await system_view(store).catalog_item_ids()).values())
        result = import_package(
            package,
            origin=f"the file {path.name}",
            already_loaded=already,
            installed_by=LOCAL.key,
            motion=motion,
            rebuild=None if kit is None else kit.rebuild,
        )
        placed = result.item_dir
        pid = await load_house(store, ledger, placed)
    except BaseException as exc:
        if placed is not None:
            discard_item_dir(placed)
        for unheld in await store.release_imported(added, owner=LOCAL.key):
            remove_stored_item(unheld)
        if not isinstance(exc, (CatalogImportError, ClsError, OSError)):
            raise
        print(f"{path.name}: refused: {exc}")
        return 1
    finally:
        if kit is not None:
            await asyncio.to_thread(shutil.rmtree, kit.directory, ignore_errors=True)
    if kit is not None:
        print(
            f"{result.manifest.id}: rebuilt leaf by leaf, {kit.said['leaves_built']} of "
            f"{kit.said['leaves']} leaves built"
        )
    print(f"{result.manifest.id}: imported pid={pid}")
    return 0


def _run_toolchain(args: argparse.Namespace) -> int:
    """Print this installation's toolchain report; with ``--expect``, 1 where it is
    not the release's, each difference named on standard error, and 2 where the
    release's report cannot be read."""
    try:
        here = report()
    except (ItemKeyError, OSError) as failed:
        print(f"error: the toolchain cannot be read here: {failed}", file=sys.stderr)
        return 2
    print(written(here), end="")
    if args.expect is None:
        return 0
    try:
        release = expected(args.expect)
    except ReportUnreadable as failed:
        print(f"error: {shown(args.expect)}: {shown(failed)}", file=sys.stderr)
        return 2
    found = differences(here, release)
    for difference in found:
        print(f"differs: {shown(difference)}", file=sys.stderr)
    if found:
        print(
            "This installation keys leaves apart from the release: it will not find what an "
            "installation of the release built, nor will one find what this builds.",
            file=sys.stderr,
        )
        return 1
    print("the toolchain is the release's", file=sys.stderr)
    return 0


def main(
    argv: list[str] | None = None,
    *,
    store: Store | None = None,
    ledger: Ledger | None = None,
) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "toolchain":
        # Before a store or a ledger is made: it reads neither.
        return _run_toolchain(args)
    ledger = ledger or default_ledger()

    if args.command == "list":
        for row in asyncio.run(list_state(store or Store(), args.catalog_dir)):
            tag = f"loaded pid={row['project_id']}" if row["loaded"] else "not loaded"
            print(f"{row['id']}  [{tag}]")
        return 0

    store = store or Store()
    if args.command in ("load", "reload"):
        return asyncio.run(_run_load(args, store, ledger, args.catalog_dir))
    if args.command == "clear":
        return asyncio.run(_run_clear(args, store, ledger))
    if args.command == "import":
        return asyncio.run(_run_import(args, store, ledger))
    if args.command == "remove":
        return asyncio.run(_run_remove(args, store, ledger))
    return 2
