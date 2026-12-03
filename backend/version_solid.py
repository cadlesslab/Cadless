"""Keeping a built version's solid in the solid store.

Best effort, once the version and its files are saved. A version is its code
and its files whether or not its solid is kept, so a solid that is not stored
leaves the version as it would have been, its ``root_key`` unset. A refusal
or a fault is logged; a build that left no solid, or a machine with no worker,
is not, since neither is anything gone wrong.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from pathlib import Path

from cadless.artifact_kinds import SOLID_FILE
from cadless.config import settings
from cadless.item_key import ItemKeyError
from cadless.param_types import literal_types
from cadless.params import extract_params
from cadless.scoped_store import AnyStore
from cadless.solid_store import SolidRefused, SolidStore

logger = logging.getLogger(__name__)


async def keep_solid(
    store: AnyStore, version_id: int, run_dir: Path, code: str | None
) -> str | None:
    """Store the solid the build in ``run_dir`` left as ``version_id``'s root; return its key.

    ``code`` is what the version was built from, keyed with its params typed as
    their literals are written: a generated script declares no types, and runs
    with what its literals say. ``None`` where the build left no solid, or where
    it was not stored.

    ``store`` is ``AnyStore`` because that is what the function accepts and what
    its own test hands it; a route hands it its scoped view, and the import check
    on the modules a route hands that view to keeps it there.
    """
    # With no worker nothing could measure the solid, and nothing is stored
    # unmeasured: so the store's directory is not even made.
    if not code or not settings.worker_url:
        return None
    try:
        alone = await asyncio.to_thread(_set_apart, run_dir)
    except OSError as failed:
        logger.warning("version %d's solid could not be set apart: %s", version_id, failed)
        return None
    if alone is None:
        return None
    try:
        params = extract_params(code)
        return await store.keep_version_solid(
            version_id,
            SolidStore.for_settings(),
            alone,
            recipe=code,
            params=params,
            types=literal_types(params),
        )
    except (ItemKeyError, SolidRefused, LookupError) as refused:
        # Quoted: a refusal can repeat what the worker said.
        logger.info("version %d's solid was not stored: %r", version_id, str(refused))
    except Exception:
        # Not passed on: the version is saved by now, and answering for it as a
        # failure would tell its caller a build that is kept had not been.
        logger.warning("version %d's solid could not be stored", version_id, exc_info=True)
    finally:
        await asyncio.to_thread(shutil.rmtree, alone, ignore_errors=True)
    return None


def _set_apart(run_dir: Path) -> Path | None:
    """A new directory in ``run_dir`` holding the build's solid alone, or ``None`` where it left none.

    Moved rather than copied: the store takes whatever of its kinds a source
    holds, and the build's own exports beside the solid are written at its
    export scale, which no key names.
    """
    solid = run_dir / SOLID_FILE
    if not solid.is_file() or solid.is_symlink():
        return None
    alone = Path(tempfile.mkdtemp(prefix="solid-", dir=run_dir))
    solid.rename(alone / SOLID_FILE)
    return alone
