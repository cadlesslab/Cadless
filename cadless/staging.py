"""A delegated build's staging directory, and taking its files out of it.

The worker mounts staging and nothing else of storage, so whatever it runs can
write there and nowhere else. What a build leaves there is therefore read as a
stranger's would be: once, from a directory opened without following a link,
each file opened relative to that directory, and only a plain file with one
link, under a name a build writes and under a size cap. Everything after the
copy reads the copy, never staging, so nothing a build left running could change
what was read after it was read.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import stat
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO

from cadless.artifact_kinds import (
    ASSEMBLY_FILES,
    KIT_FILE,
    LEVEL_FILES,
    PART_KINDS,
    SOLID_FILE,
    SOLID_KINDS,
    earlier_leaf,
    earlier_part_solid,
    earlier_solid_file,
    leaf_number,
    part_solid_number,
    solid_file_number,
)
from cadless.assembly_tree import MAX_LAYOUT_BYTES, MAX_PARTS
from cadless.held_files import create, hold_dir, is_named, write_new

logger = logging.getLogger(__name__)

#: How much of a file is read at a time while it is copied.
_CHUNK = 1 << 20


class StagingRefused(ValueError):
    """What a build left in staging is not what a build writes, so none of it is taken."""


def build_file(name: str) -> bool:
    """Whether ``name`` is one a build writes, and so one that is taken.

    A part file is ``model.<kind>`` or ``model_p<N>.<kind>`` for a part kind, its
    number written as the writer writes it: plain ASCII digits with no leading
    zero. A number spelled any other way is one the reader would parse to the
    same part as the writer's own spelling, and two files claiming one part is
    the filing mistake the names exist to prevent, so such a name is not taken.
    The whole-assembly files, the solid a build leaves for the solid store and
    the coarser meshes a measurement writes of a stored one are taken by their
    exact names, and a closure's leaves and the files a build keeps of each
    distinct solid by the writer's own spelling of their number, as part files
    are.
    """
    if name in ASSEMBLY_FILES.values() or name in (SOLID_FILE, KIT_FILE, *LEVEL_FILES):
        return True
    if leaf_number(name) is not None or part_solid_number(name) is not None:
        return True
    if any(solid_file_number(kind, name) is not None for kind in SOLID_KINDS):
        return True
    stem, dot, kind = name.rpartition(".")
    if not dot or kind not in PART_KINDS:
        return False
    if stem == "model":
        return True
    number = stem.removeprefix("model_p")
    return number != stem and number.isascii() and number.isdigit() and number == str(int(number))


#: What the glTF writer names the data it writes beside a file before the file.
_GLTF_DATA = ".bin.tmp"


def _earlier_build_file(name: str) -> bool:
    """Whether ``name`` is a file an earlier build left in a run directory.

    Wider than :func:`build_file` on purpose, matching what a build clears before
    it writes: any ``model_p*`` of a part kind, however it is numbered, so that
    nothing an earlier run left can be read as this one's. The data the glTF
    writer leaves beside a glb it did not finish is one, though never taken.
    """
    if name.endswith(_GLTF_DATA):
        return _earlier_build_file(name.removesuffix(_GLTF_DATA) + ".glb")
    if name in ASSEMBLY_FILES.values() or name in (SOLID_FILE, KIT_FILE, *LEVEL_FILES):
        return True
    if earlier_leaf(name) or earlier_part_solid(name) or earlier_solid_file(name):
        return True
    stem, dot, kind = name.rpartition(".")
    return bool(dot) and kind in PART_KINDS and (stem == "model" or stem.startswith("model_p"))


def open_run(root: Path) -> Path:
    """Make a new, empty staging directory for one build, and return its real path.

    Real rather than as configured: the worker refuses an export directory it
    cannot find inside staging once its links are resolved, and reports the paths
    it wrote under the resolved one, which is the path they are matched against.
    """
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root.resolve() / uuid.uuid4().hex
    run_dir.mkdir()
    return run_dir


def _check(found: os.stat_result, name: str, cap: int) -> None:
    if not stat.S_ISREG(found.st_mode):
        raise StagingRefused(f"{name} is not a plain file")
    if found.st_nlink != 1:
        raise StagingRefused(f"{name} has another link to it")
    if found.st_size > cap:
        raise StagingRefused(f"{name} is {found.st_size} bytes, past the cap of {cap}")


def hold(directory: Path) -> int:
    """Open ``directory`` without following a link, and return its descriptor.

    Every file is then opened relative to the descriptor, so the directory cannot
    be swapped for a link between one file and the next. The caller closes it.

    Raises :class:`StagingRefused` where the directory is gone or is a link.
    """
    try:
        return hold_dir(directory)
    except FileNotFoundError:
        raise StagingRefused("the build's directory is gone") from None
    except OSError as refused:
        # A directory replaced by a link is not followed: opened without
        # following, it answers ENOTDIR or ELOOP depending on the platform.
        raise StagingRefused(
            f"the build's directory could not be opened as one: {refused.strerror}"
        ) from None


def check_held(held: int, names: Iterable[str], cap: int) -> int:
    """Refuse unless every one of ``names`` is a plain file with one link, within ``cap``.

    ``names`` are read in the held directory. Returns their size in all. Raises
    :class:`StagingRefused` naming the first that is not, that has gone since it
    was listed, or that cannot be read.
    """
    total = 0
    for name in names:
        try:
            found = os.stat(name, dir_fd=held, follow_symlinks=False)
        except FileNotFoundError:
            raise StagingRefused(f"{name} was removed while it was taken") from None
        except PermissionError:
            raise StagingRefused(f"{name} could not be read") from None
        _check(found, name, cap)
        total += found.st_size
    return total


def copy_file(held: int, name: str, dest: Path | int, cap: int) -> tuple[int, str]:
    """Copy ``name`` out of the held directory into ``dest``, checking it again once open.

    ``dest`` is a directory, or a descriptor of one held open, which the copy is
    then made in. Returns the size and the sha256 of the bytes written, which are
    what was read.

    Raises :class:`StagingRefused` where it has become a link or gone, is not a
    plain file with one link within ``cap`` once open, or grows past ``cap`` while
    it is read; nothing of it is left in ``dest`` then. Raises ``OSError`` where
    ``dest`` cannot be held -- a link stands in its place -- or ``name`` is taken
    there.
    """
    with _open_taken(held, name, cap) as reader:
        if isinstance(dest, int):
            return _copy_into(reader, name, dest, cap)
        # Into ``dest`` held, not wherever a link in its place points.
        into = hold_dir(dest)
        try:
            return _copy_into(reader, name, into, cap)
        finally:
            os.close(into)


def _copy_into(reader: BinaryIO, name: str, into: int, cap: int) -> tuple[int, str]:
    """:func:`copy_file`'s copy, made new in the directory ``into`` holds."""
    made = create(into, name, 0o644)
    try:
        with made as writer:
            copied = 0
            digest = hashlib.sha256()
            for chunk in _chunks(reader, name, cap):
                copied += len(chunk)
                writer.write(chunk)
                digest.update(chunk)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(name, dir_fd=into)
        raise
    return copied, digest.hexdigest()


def digest_file(held: int, name: str, cap: int) -> tuple[int, str]:
    """The size and sha256 of ``name`` in the held directory, read as :func:`copy_file` reads it.

    Nothing is written. Raises :class:`StagingRefused` as :func:`copy_file` does.
    """
    with _open_taken(held, name, cap) as reader:
        size = 0
        digest = hashlib.sha256()
        for chunk in _chunks(reader, name, cap):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def read_file(held: int, name: str, cap: int) -> bytes:
    """``name`` in the held directory, read whole as :func:`copy_file` reads it.

    Raises :class:`StagingRefused` as :func:`copy_file` does.
    """
    with _open_taken(held, name, cap) as reader:
        return b"".join(_chunks(reader, name, cap))


def open_file(held: int, name: str, cap: int) -> BinaryIO:
    """``name`` in the held directory, opened for reading as :func:`copy_file` opens it.

    For a reader that reads it in parts rather than whole; the caller closes it.
    Raises :class:`StagingRefused` as :func:`copy_file` does.
    """
    return _open_taken(held, name, cap)


def write_file(held: int, name: str, data: bytes) -> None:
    """Write ``data`` into the held directory as ``name``, a file made new for it.

    Made, never opened: whatever is at ``name`` already -- a link to anywhere, a
    file -- is refused rather than written through or into. Nothing of it is left
    where the write fails.

    Raises :class:`StagingRefused` where ``name`` is there already, ``ValueError``
    where it is not one entry's name, and ``OSError`` where it cannot be written.
    """
    try:
        write_new(held, name, data, 0o644)
    except FileExistsError:
        raise StagingRefused(f"{name} is there already") from None


def _open_taken(held: int, name: str, cap: int) -> BinaryIO:
    """``name`` in the held directory, opened for reading without following a link, and
    checked once open as a plain file with one link within ``cap``.

    Checked before it is read through, and closed where it is refused: a directory
    planted under the name opens as a file does, and would otherwise fail the reader's
    own open, leaving the descriptor open with no one to close it.
    """
    try:
        source = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=held)
    except OSError as refused:
        # Not followed: a file swapped for a link since the first look is no
        # longer the build's to take, nor is one that has gone, nor one the
        # build made unreadable.
        if refused.errno == errno.ELOOP:
            raise StagingRefused(f"{name} was replaced by a link") from None
        if refused.errno == errno.ENOENT:
            raise StagingRefused(f"{name} was removed while it was taken") from None
        if refused.errno in (errno.EACCES, errno.EPERM):
            raise StagingRefused(f"{name} could not be read") from None
        raise
    try:
        _check(os.fstat(source), name, cap)
        return open(source, "rb")
    except BaseException:
        os.close(source)
        raise


def _chunks(reader, name: str, cap: int) -> Iterator[bytes]:
    """What ``reader`` holds, a chunk at a time, refused once it grows past ``cap``."""
    read = 0
    while chunk := reader.read(_CHUNK):
        read += len(chunk)
        if read > cap:
            raise StagingRefused(f"{name} grew past the cap of {cap} while it was read")
        yield chunk


def take_run(
    run_dir: Path,
    dest: Path | int,
    *,
    cap: int,
    max_files: int,
    max_bytes: int,
    solid_cap: int,
    leaves_only: bool = False,
) -> frozenset[str]:
    """Copy a build's files out of ``run_dir`` into ``dest``, and return their names.

    ``dest`` is a directory, made where it is not there, or a descriptor of one
    held open, which everything here is then done in: listed, cleared and written
    through the descriptor, so the directory, or one above it, swapped for a link
    leads nothing here anywhere else.

    Every other name a build writes is checked before anything is copied, so a
    refused run leaves ``dest`` as it was. Then the files an earlier build left in
    ``dest`` are removed, as a build clears its own directory before it writes:
    left in place, an earlier run's extra parts would be read as this run's.
    Other files in ``dest`` -- the motion file and the guide frames the api writes
    there itself -- are left alone. Names a build does not write are not copied.

    Raises :class:`StagingRefused` where the directory is gone or has been
    replaced by a link, or where a name a build writes is anything but a plain
    file with one link and at most ``cap`` bytes, or where there are more than
    ``max_files`` of them or more than ``max_bytes`` in all: each file taken
    becomes a row the api keeps, and a build can name as many as it likes. Each
    file is checked again once it is open, and a file that changed between the
    two looks -- which takes something still writing staging -- is refused, and
    the files copied before it are removed again. Raises ``OSError`` where
    ``dest`` cannot be held -- a link stands in its place -- before anything in
    it is cleared.

    The solid a build leaves for the solid store, the leaves a closure built
    and the distinct solids a build of several parts leaves, are taken last, on
    a best-effort basis: each only where it fits what the files taken before it
    leave of the byte caps, and neither a refusal of one nor a failure to copy
    it fails a build that would have passed without it. One that is not taken
    is left; a build's part solids are taken with its layout, all or none, and
    only numbered from nought with no gap. The solid counts
    against ``max_files``; the leaves and part solids do not, since a build has
    one for each solid it built, but more of them than a build may have parts
    refuse the run, as more files do.

    The solid, each leaf and each part solid are held to ``solid_cap`` as well,
    and the layout to :data:`MAX_LAYOUT_BYTES`, so none that whatever reads it
    would refuse is copied.

    ``leaves_only`` takes a closure's leaves and nothing else, and clears only
    ``dest``'s earlier leaves: what a build that failed wrote is no build's
    files, a STEP file a kill cut short among them, while each leaf a failed
    closure built is whole, and is stored for itself.
    """
    held = hold(run_dir)
    try:
        names, solid, leaves, part_solids, kit = _listed(held, max_files, leaves_only)
        _check_files(held, names, cap, max_bytes)
        if isinstance(dest, int):
            into, ours = dest, False
        else:
            dest.mkdir(parents=True, exist_ok=True)
            # Held once, and every file cleared, copied and taken back through
            # it, so a link put in its place, or above it, then or later, has
            # nothing written or removed where it points.
            into, ours = hold_dir(dest), True
    except BaseException:
        os.close(held)
        raise
    try:
        for earlier in os.listdir(into):
            if earlier_leaf(earlier) if leaves_only else _earlier_build_file(earlier):
                _unlink(into, earlier)
        copied, kept = 0, []
        try:
            for name in names:
                size, _ = copy_file(held, name, into, cap)
                copied += size
                kept.append(name)
                if copied > max_bytes:
                    raise StagingRefused(
                        f"the build's files grew past the cap of {max_bytes} in all"
                    )
            extras = [SOLID_FILE] if solid and len(names) < max_files else []
            for name in [*extras, *sorted(leaves, key=leaf_number)]:
                size = _take_if_it_fits(held, name, into, min(cap, solid_cap, max_bytes - copied))
                if size is not None:
                    copied += size
                    kept.append(name)
            laid_out = sorted(part_solids, key=part_solid_number)
            whole = [part_solid_number(name) for name in laid_out] == list(range(len(laid_out)))
            if kit and laid_out and whole:
                # Each held to what reads it as well, so one past that is never
                # copied only to be refused once it is.
                taking = [(name, min(cap, solid_cap)) for name in laid_out]
                taking.append((KIT_FILE, min(cap, MAX_LAYOUT_BYTES)))
                copied += _take_all_or_none(held, taking, into, max_bytes - copied, kept)
            elif kit or laid_out:
                logger.info("the build's part solids were left in staging: not a whole set")
        except BaseException:
            for name in kept:
                _unlink(into, name, missing_ok=True)
            raise
    finally:
        if ours:
            os.close(into)
        os.close(held)
    return frozenset(kept)


def check_run(directory: Path, *, cap: int, max_files: int, max_bytes: int) -> list[str]:
    """Refuse what a build left in ``directory`` where :func:`take_run` would refuse
    it before copying anything, and return the names of the build's files those
    checks passed.

    For a build that wrote straight into the directory its files are filed from,
    with no staging between: held to the checks a build's files are taken by, so
    it is refused in the same words whichever way it ran. Nothing is copied or
    removed. Raises :class:`StagingRefused` as :func:`take_run` does.
    """
    held = hold(directory)
    try:
        names = _listed(held, max_files, leaves_only=False)[0]
        _check_files(held, names, cap, max_bytes)
    finally:
        os.close(held)
    return names


def _listed(
    held: int, max_files: int, leaves_only: bool
) -> tuple[list[str], bool, list[str], list[str], bool]:
    """The held directory's names a build writes, sorted, and whether it left a solid,
    its leaves, its part solids and whether it left a layout, as :func:`take_run`
    takes them."""
    names, solid, leaves, part_solids, kit = [], False, [], [], False
    # Counted as listed, so a directory of a million entries is refused
    # without first being held whole.
    with os.scandir(held) as entries:
        for entry in entries:
            if entry.name == SOLID_FILE:
                solid = not leaves_only
            elif entry.name == KIT_FILE:
                kit = not leaves_only
            elif leaf_number(entry.name) is not None:
                leaves.append(entry.name)
                if len(leaves) > MAX_PARTS:
                    raise StagingRefused(f"the build left leaves past the cap of {MAX_PARTS}")
            elif part_solid_number(entry.name) is not None:
                if not leaves_only:
                    part_solids.append(entry.name)
                if len(part_solids) > MAX_PARTS:
                    raise StagingRefused(f"the build left part solids past the cap of {MAX_PARTS}")
            elif build_file(entry.name) and not leaves_only:
                names.append(entry.name)
                if len(names) > max_files:
                    raise StagingRefused(f"the build left files past the cap of {max_files}")
    names.sort()
    return names, solid, leaves, part_solids, kit


def _check_files(held: int, names: list[str], cap: int, max_bytes: int) -> None:
    total = check_held(held, names, cap)
    if total > max_bytes:
        raise StagingRefused(f"the build left {total} bytes, past the cap of {max_bytes}")


def _unlink(dest: Path | int, name: str, *, missing_ok: bool = False) -> None:
    """Remove ``name`` from ``dest``, a directory or a descriptor of one held open."""
    try:
        if isinstance(dest, int):
            os.unlink(name, dir_fd=dest)
        else:
            (dest / name).unlink()
    except FileNotFoundError:
        if not missing_ok:
            raise


def _take_all_or_none(
    held: int, names: list[tuple[str, int]], dest: Path | int, room: int, kept: list[str]
) -> int:
    """Copy every one of ``names`` into ``dest``, adding each to ``kept``, or none; return the bytes.

    Each name comes with its own cap. Where any is not taken -- past its cap or
    what ``room`` leaves, not a plain file, or a copy that fails -- those copied
    are removed again and nothing is: a build stored part by part with a part
    missing would store a tree with a hole in it.
    """
    copied = 0
    for place, (name, cap) in enumerate(names):
        size = _take_if_it_fits(held, name, dest, min(cap, room - copied))
        if size is None:
            # Kept as each is taken, so a raise between them still has them removed.
            for taken, _ in names[:place]:
                _unlink(dest, taken, missing_ok=True)
                kept.remove(taken)
            return 0
        copied += size
        kept.append(name)
    return copied


def _take_if_it_fits(held: int, name: str, dest: Path | int, room: int) -> int | None:
    """Copy ``name`` into ``dest`` where it is within ``room`` and return its size; say why where it is left."""
    try:
        check_held(held, [name], room)
        size, _ = copy_file(held, name, dest, room)
    except StagingRefused as left:
        logger.info("%s was left in staging: %s", name, left)
        return None
    except OSError as failed:
        # Said louder than a refusal: a copy that fails is the disk's doing,
        # not the build's. What was copied of it is already removed.
        logger.warning("%s could not be copied out of staging: %s", name, failed)
        return None
    return size


def build_files_in(directory: str | None) -> dict[str, tuple[int, int, int]]:
    """Each file of a build's in ``directory``, with its inode, size and modification time.

    Empty where there is no directory yet, or a file in its place, which a
    child cannot write into and fails for. Raises :class:`OSError` where a
    directory cannot be listed. A closure's leaves are left out, as the process
    that ran the child writes them, after it.
    """
    if not directory:
        return {}
    try:
        with _directory_of(directory) as listed:
            return _files_in(listed)
    except (FileNotFoundError, NotADirectoryError):
        return {}


def remove_written_since(directory: str | None, before: dict[str, tuple[int, int, int]]) -> None:
    """Remove each build file in ``directory`` that is new or changed since ``before`` was read.

    For a build that failed: what it wrote is no build's files, a STEP file a
    kill cut short among them, and whoever lists the directory would take them as
    one. Only what it wrote: a directory is reused across runs, and what an
    earlier one left that this one did not touch is that run's, not this one's.
    Listed and removed through one hold of the directory where it is held, so a
    link put in place of it, or of one between it and the held one, leads
    nothing removed elsewhere.
    """
    if not directory:
        return
    try:
        with _directory_of(directory) as listed:
            after = _files_in(listed)
            for name, mark in after.items():
                if before.get(name) != mark:
                    try:
                        if isinstance(listed, int):
                            os.unlink(name, dir_fd=listed)
                        else:
                            Path(listed, name).unlink(missing_ok=True)
                    except FileNotFoundError:
                        pass
                    except OSError as left:
                        logger.warning(
                            "%s, written by a build that failed, was left: %s", name, left
                        )
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as unread:
        logger.warning("what a build that failed wrote in %s was left: %s", directory, unread)


@contextmanager
def _directory_of(directory: str) -> Iterator[int | str]:
    """A held directory's descriptor, or any other directory's path as given: one a
    caller names through a link of its own is listed through it."""
    if not is_named(directory):
        yield directory
        return
    held = hold_dir(directory)
    try:
        yield held
    finally:
        os.close(held)


def _files_in(listed: int | str) -> dict[str, tuple[int, int, int]]:
    found = {}
    with os.scandir(listed) as entries:
        for entry in entries:
            if not _earlier_build_file(entry.name) or earlier_leaf(entry.name):
                continue
            with suppress(FileNotFoundError):
                seen = entry.stat(follow_symlinks=False)
                if not stat.S_ISDIR(seen.st_mode):
                    found[entry.name] = (seen.st_ino, seen.st_size, seen.st_mtime_ns)
    return found


_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _enter(name: str | Path, dir_fd: int | None = None) -> int:
    """Open a directory without following a link, and make it the owner's to change.

    One the build made unreadable is first made readable through a handle on it
    taken without following a link, so the change lands on that directory even
    if its name is swapped for a link meanwhile, and the open after it refuses
    the link.
    """
    try:
        held = os.open(name, _DIRECTORY, dir_fd=dir_fd)
    except PermissionError:
        if not hasattr(os, "O_PATH"):
            # Not Linux: no handle can be taken on it without following a link,
            # so it is left rather than changed through a name a link may hold.
            raise OSError(
                errno.ENOSYS, f"{name} is unreadable, and this host cannot reopen it safely"
            ) from None
        pinned = os.open(name, os.O_PATH | os.O_NOFOLLOW, dir_fd=dir_fd)
        try:
            if not stat.S_ISDIR(os.fstat(pinned).st_mode):
                raise
            os.chmod(f"/proc/self/fd/{pinned}", 0o700)
        finally:
            os.close(pinned)
        held = os.open(name, _DIRECTORY, dir_fd=dir_fd)
    try:
        os.fchmod(held, 0o700)
    except BaseException:
        os.close(held)
        raise
    return held


def _identity(held: int) -> tuple[int, int]:
    found = os.fstat(held)
    return found.st_dev, found.st_ino


def _remove_tree(run_dir: Path | str, dir_fd: int | None = None) -> None:
    """Remove ``run_dir`` and everything under it, by descriptor and without recursing.

    ``run_dir`` is a name in the directory ``dir_fd`` is open on, where one is
    given, so that a link put in place of that directory, or of one above it,
    leads the removal nowhere.

    A build can leave a tree deeper than the interpreter recurses or than a path
    can name, and directories it has made unreadable; a removal that raised on
    any of them would leave the tree in staging for good. So one directory is
    held open at a time, entered by name and left through its ``..``.

    That ``..`` is taken only where it is the very directory it was entered
    from. A build still running -- one whose worker never answered -- can move
    the directory being removed out of the tree, and its ``..`` is then
    another's: staging itself, or one above it. Raises ``OSError`` there,
    leaving the rest in place. Within staging nothing is checked further: such
    a build can already write and remove anything there itself.
    """
    here = _enter(run_dir, dir_fd)
    # Each name entered, with the directory it was entered from.
    entered: list[tuple[str, tuple[int, int]]] = []
    try:
        while True:
            below = None
            with os.scandir(here) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        below = entry.name
                        break
                    os.unlink(entry.name, dir_fd=here)
            if below is not None:
                inner = _enter(below, here)
                entered.append((below, _identity(here)))
                os.close(here)
                here = inner
            elif entered:
                name, came_from = entered.pop()
                outer = os.open("..", _DIRECTORY, dir_fd=here)
                os.close(here)
                here = outer
                if _identity(here) != came_from:
                    raise OSError(
                        errno.ESTALE,
                        f"{name} was moved out of {run_dir} while it was removed; the rest is left",
                    )
                os.rmdir(name, dir_fd=here)
            else:
                break
    finally:
        os.close(here)
    os.rmdir(run_dir, dir_fd=dir_fd)


def remove_held_run(held: int, name: str) -> None:
    """Remove the directory ``name`` in the one ``held`` is open on, and what is in it.

    Logged and not raised, as :func:`remove_run` is, and for its reasons. A link
    at ``name`` is removed rather than followed.
    """
    try:
        if stat.S_ISLNK(os.stat(name, dir_fd=held, follow_symlinks=False).st_mode):
            os.unlink(name, dir_fd=held)
        else:
            _remove_tree(name, held)
    except FileNotFoundError:
        return
    except OSError:
        logger.warning("could not remove the staging directory %s", name, exc_info=True)


def remove_run(run_dir: Path) -> None:
    """Remove a build's staging directory and what is in it.

    A failure is logged and not raised: the build's files were already taken, or
    the build already failed, and a directory left behind holds nothing the api
    reads again.
    """
    try:
        if run_dir.is_symlink():
            run_dir.unlink()
        else:
            _remove_tree(run_dir)
    except FileNotFoundError:
        return
    except OSError:
        logger.warning("could not remove the staging directory %s", run_dir, exc_info=True)
