"""Keeping a built version's solid in the solid store.

Best effort, once the version and its files are saved, and after the route that
saved it has answered: storing waits at the store's gate and for a worker, then
measures, and a version is its code and its files whether or not its solid is
kept. So a solid that is not stored leaves the version as it would have been,
its ``root_key`` unset. A refusal or a fault is logged; a build that left no
solid, or a machine with no worker, is not, since neither is anything gone
wrong.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path

from backend.solid_tasks import SolidTasks
from cadless.artifact_kinds import (
    KIT_FILE,
    SOLID_FILE,
    earlier_part_solid,
    part_solid_file,
    part_solid_number,
)
from cadless.assembly_tree import MAX_LAYOUT_BYTES
from cadless.config import settings
from cadless.item_key import ItemKeyError
from cadless.members import kit_record
from cadless.param_types import literal_types
from cadless.params import extract_params
from cadless.scoped_store import AnyStore
from cadless.solid_store import SolidRefused, SolidStore
from cadless.staging import StagingRefused, hold, read_file

logger = logging.getLogger(__name__)

#: Where, under the artifacts directory, a solid is set apart until it is
#: stored: in no run's own directory, so it outlives the run it came from, and
#: where the routes make those directories, so it is moved there, not copied.
_SET_APART_IN = "_staging"


async def keep_solid(
    tasks: SolidTasks,
    store: AnyStore,
    version_id: int,
    run_dir: Path,
    code: str | None,
    *,
    built_on: str | None,
) -> None:
    """Set apart what the build in ``run_dir`` left for the store, and store it as ``version_id``'s root in a task.

    A build of one part left its solid; one of several left each distinct solid
    and its layout, stored part by part under one members node.

    Returns once the solid is set apart, before anything is stored: ``run_dir``
    may then be removed, and the caller answers without waiting on the store.

    ``code`` is what the version was built from, keyed with its params typed as
    their literals are written: a generated script declares no types, and runs
    with what its literals say. ``built_on`` is the toolchain the build's reply
    names, which the solid is stored only if it is keyed with.

    ``store`` is ``AnyStore`` because that is what the function accepts and what
    its own test hands it; a route hands it its scoped view, and the import check
    on the modules a route hands that view to keeps it there.
    """
    # With no worker nothing could measure the solid, and nothing is stored
    # unmeasured: so nothing is even set apart.
    if not code or not settings.worker_url:
        return
    try:
        alone = await asyncio.to_thread(
            _set_apart, run_dir, Path(store.artifacts_dir) / _SET_APART_IN
        )
    except OSError as failed:
        logger.warning("version %d's solid could not be set apart: %s", version_id, failed)
        return
    if alone is not None:
        tasks.start(_stored(store, version_id, alone, code, built_on))


async def _stored(
    store: AnyStore, version_id: int, alone: Path, code: str, built_on: str | None
) -> str | None:
    """Store the solid or solids set apart in ``alone`` as ``version_id``'s root; its key, or ``None``."""
    try:
        params = extract_params(code)
        if (alone / SOLID_FILE).is_file():
            return await store.keep_version_solid(
                version_id,
                SolidStore.for_settings(),
                alone,
                recipe=code,
                params=params,
                types=literal_types(params),
                built_on=built_on,
            )
        parts, sources = await asyncio.to_thread(_laid_out, alone)
        return await store.keep_version_tree(
            version_id,
            SolidStore.for_settings(),
            sources,
            parts,
            recipe=code,
            params=params,
            types=literal_types(params),
            built_on=built_on,
        )
    except (ItemKeyError, SolidRefused, LookupError) as refused:
        # Quoted: a refusal can repeat what the worker said.
        logger.info("version %d's solid was not stored: %r", version_id, str(refused))
    except Exception:
        # Not passed on: the version is saved, and its solid is the store's to
        # keep or not; nothing waits on the answer to be told otherwise.
        logger.warning("version %d's solid could not be stored", version_id, exc_info=True)
    finally:
        await asyncio.to_thread(shutil.rmtree, alone, ignore_errors=True)
    return None


def _set_apart(run_dir: Path, into: Path) -> Path | None:
    """A new directory in ``into`` holding the build's solids alone, or ``None`` where it left none.

    The solid of a build of one part, or the distinct solids of a build of
    several and its layout. Moved rather than copied, so what the run keeps is
    the build's own exports, at its export scale, and the solids go to the store
    alone.
    """
    solid = run_dir / SOLID_FILE
    if _plain(solid):
        names = [SOLID_FILE]
    elif _plain(run_dir / KIT_FILE):
        names = [
            KIT_FILE,
            *(p.name for p in run_dir.iterdir() if earlier_part_solid(p.name) and _plain(p)),
        ]
    else:
        return None
    into.mkdir(parents=True, exist_ok=True)
    alone = Path(tempfile.mkdtemp(prefix="solid-", dir=into))
    try:
        for name in names:
            (run_dir / name).rename(alone / name)
    except OSError:
        shutil.rmtree(alone, ignore_errors=True)
        raise
    return alone


def _plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _laid_out(alone: Path) -> tuple[list[dict], list[Path]]:
    """The layout set apart in ``alone``, and a directory holding each solid it places, by number.

    Raises :class:`SolidRefused` where the layout cannot be read or is not one,
    or where the solids set apart are not each solid it places, once: a build
    stored with a part missing, or with one nothing places, is not the build.
    """
    # Read as a build's files are taken, since, set apart by name, it is still
    # whatever the build left under that name.
    try:
        held = hold(alone)
        try:
            data = read_file(held, KIT_FILE, MAX_LAYOUT_BYTES)
        finally:
            os.close(held)
    except StagingRefused as refused:
        raise SolidRefused(f"the build's layout was refused: {refused}") from None
    try:
        sent = json.loads(data)
    except ValueError as error:
        raise SolidRefused(f"the build's layout is not JSON: {error}") from None
    except RecursionError:
        # Nested deeper than the parser goes, which no layout a build writes is.
        raise SolidRefused("the build's layout is nested past what can be read") from None
    parts = kit_record(sent.get("parts") if isinstance(sent, dict) else None)
    if parts is None:
        raise SolidRefused("the build's layout is not one of a build of several parts")
    count = max(part["solid"] for part in parts) + 1
    numbers = [part_solid_number(p.name) for p in alone.iterdir() if p.name != KIT_FILE]
    left = sorted(n for n in numbers if n is not None)
    if None in numbers or left != list(range(count)):
        raise SolidRefused(
            f"the build left solids {left}, where its layout places solids 0 to {count - 1}"
        )
    sources = []
    for number in range(count):
        source = alone / str(number)
        source.mkdir()
        (alone / part_solid_file(number)).rename(source / SOLID_FILE)
        sources.append(source)
    return parts, sources
