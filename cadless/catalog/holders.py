"""Whose received catalogue a directory is.

A received item belongs to whoever placed it. On a machine nobody hosts that is
its one user, whose catalogue is the shared one every build has always had:
what the catalog CLI imports, and what an operator puts in front of everybody on
a build that hosts several people. Any other principal's items go to a root of
their own, so one visitor's download is neither shown to another nor in the way
of the same item received by another.

A holder is named by a key: :data:`SHARED`, or the principal's own key. It is
also the owner the item's catalogue project is filed under, so the directory an
item sits in and the row it is loaded as cannot disagree about whose it is.

A principal's root is named by a digest of its key, never by the key itself: a
key is opaque, can be long, and can hold ``/``. The key is written beside the
items in :data:`OWNER_FILE` and a folder is taken as a principal's only when the
key it names digests to the folder's name, so a folder nobody claimed this way
is never loaded as anybody's.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path

from cadless.config import settings
from cadless.held_files import held_dir, replace
from cadless.identity import RESERVED_PREFIX, SYSTEM_KEY

logger = logging.getLogger(__name__)

#: The shared received root, under the data directory.
IMPORTED_DIRNAME = "imported-catalog"
#: Where each principal's received root is kept, under the data directory.
PRINCIPALS_DIRNAME = "imported-by-principal"
#: The file in a principal's root naming the key it belongs to.
OWNER_FILE = "owner.json"
#: The holder of the shared catalogue: the build's own key, which is the owner
#: its catalogue projects have always been filed under.
SHARED = SYSTEM_KEY
# How many hex digits of a key's digest name its root: enough that two keys
# landing on one folder is not a case worth handling, which `claim_root`
# refuses rather than shares should it ever happen.
_DIGEST_HEX = 32


def holder_for(principal_key: str) -> str:
    """Whose catalogue what the principal keyed ``principal_key`` receives goes into.

    This machine's own user and the build itself hold the shared one; a build's
    resolver can never answer with either (:func:`cadless.identity.check_principal`
    refuses the reserved prefix), so every hosted visitor holds their own.
    """
    return SHARED if principal_key.startswith(RESERVED_PREFIX) else principal_key


def holder_dir_name(holder: str) -> str:
    """The folder a principal's received root is named by."""
    return "p-" + hashlib.sha256(holder.encode("utf-8")).hexdigest()[:_DIGEST_HEX]


def principals_root() -> Path:
    return settings.data_dir / PRINCIPALS_DIRNAME


def received_root(holder: str) -> Path:
    """Where ``holder``'s received items live."""
    if holder == SHARED:
        return settings.data_dir / IMPORTED_DIRNAME
    return principals_root() / holder_dir_name(holder)


def received_roots_seen_by(holder: str) -> tuple[Path, ...]:
    """The received roots ``holder`` sees, its own first.

    A principal sees the shared catalogue as well as its own, as it sees the
    bundled one; the shared catalogue sees only itself.
    """
    if holder == SHARED:
        return (received_root(SHARED),)
    return (received_root(holder), received_root(SHARED))


def _claimed_by(root: Path) -> str | None:
    """The key ``root`` names in its owner file, where that key digests to the
    root's name; ``None`` otherwise."""
    try:
        data = json.loads((root / OWNER_FILE).read_text())
    except (OSError, ValueError):
        return None
    key = data.get("key") if isinstance(data, dict) else None
    if not isinstance(key, str) or not key or key.startswith(RESERVED_PREFIX):
        return None
    return key if holder_dir_name(key) == root.name else None


def claim_root(holder: str) -> Path:
    """``holder``'s received root, made and named for it if it was not yet.

    Raises ``ValueError`` where the folder already names another key: whatever
    wrote that, placing this holder's items beside it would hand them to
    whoever it names.
    """
    root = received_root(holder)
    if holder == SHARED:
        return root
    root.mkdir(parents=True, exist_ok=True)
    claimed = _claimed_by(root)
    if claimed == holder:
        return root
    if (root / OWNER_FILE).exists():
        raise ValueError(f"the received root {root.name} names another principal")
    with held_dir(root.resolve()) as held:
        replace(held, OWNER_FILE, json.dumps({"key": holder}).encode())
    return root


def holder_roots() -> Iterator[tuple[str, Path]]:
    """Every holder with a received root, and the root: the shared one first, then
    each principal's whose owner file checks out, in the order of their names."""
    yield SHARED, received_root(SHARED)
    try:
        entries = sorted(os.scandir(principals_root()), key=lambda entry: entry.name)
    except FileNotFoundError:
        return
    for entry in entries:
        if not entry.is_dir(follow_symlinks=False):
            continue
        key = _claimed_by(Path(entry.path))
        if key is None:
            logger.warning("passed over %s: it names no principal it can be checked by", entry.path)
            continue
        yield key, Path(entry.path)


def holder_of(path: Path) -> str | None:
    """The holder whose received root holds ``path``, or ``None`` where no
    received root does (a bundled item).

    Raises ``ValueError`` for a path under a principal's folder that names no
    key it can be checked by: nobody is known to hold what is in it.
    """
    resolved = Path(path).resolve()
    if resolved.is_relative_to(received_root(SHARED).resolve()):
        return SHARED
    parent = principals_root().resolve()
    if resolved == parent or not resolved.is_relative_to(parent):
        return None
    folder = parent / resolved.relative_to(parent).parts[0]
    key = _claimed_by(folder)
    if key is None:
        raise ValueError(f"{folder.name} names no principal it can be checked by")
    return key


def is_received(path: Path) -> bool:
    """Whether ``path`` is under a received root, whoever's it is."""
    resolved = Path(path).resolve()
    return resolved.is_relative_to(received_root(SHARED).resolve()) or resolved.is_relative_to(
        principals_root().resolve()
    )
