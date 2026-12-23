"""Writing the engine's own files into a directory it holds.

A plain write by path follows whatever is at the name: a link there is written
through, into wherever it points, and a link in place of the directory takes
every file written into it. So the directory is opened first without following
a link, and each file is made new relative to it, never opened: a name that is
there already -- a link to anywhere, or a file -- is refused rather than
written through or into. Where a file is meant to be written over, a new one is
made beside it and renamed onto the name, which takes the place of a link
there rather than following it. A lock file is the one opened where it is
there already: to append, made where it is not, never through a link.

A file is made as ``open()`` makes one, the umask deciding its mode, unless
its caller asks for less.

A failure of the system's is passed on as the :class:`OSError` it raised: a
held directory that is a link answers ``ELOOP`` or ``ENOTDIR``, a name that is
there already ``FileExistsError``. A name must be one entry of the held
directory, since one with a separator in it would follow a link among the
directories on its way, and a copy reads only a plain file; either refused is a
``ValueError``.
"""

from __future__ import annotations

import errno
import os
import shutil
import stat
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO, TextIO

from cadless.plain_file import open_plain

_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_NEW_FILE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
_APPEND = os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW
_AS_OPEN_MAKES = 0o666
#: The most of a file's name the name it is written under keeps, leaving room
#: for the rest of that name, so any name the system allows still fits.
_NAME_KEPT = 200


#: Where this process's descriptors can be named: a path through it reaches the
#: very directory a descriptor is open on, whatever that directory's own path
#: has come to lead to since.
_BY_DESCRIPTOR = "/proc/self/fd/"
#: The descriptors handed out by :func:`name_of`, and so the only ones a path
#: under ``_BY_DESCRIPTOR`` is taken to name here: any other such path is opened
#: as the path it is.
_NAMED: set[int] = set()


def name_of(held: int) -> str | None:
    """A path that reaches the directory ``held`` is open on, or ``None`` on a host with no such path.

    For a directory others can write above: whatever is put in place of it or of
    one above it, a path ending here still reaches the directory held, and
    :func:`hold_dir` takes it as a copy of ``held`` rather than opening it anew.
    Good until :func:`forget` is called, which the caller does before closing
    ``held``, as the number is then free for another file.
    """
    if not os.path.isdir(_BY_DESCRIPTOR):
        return None
    _NAMED.add(held)
    return f"{_BY_DESCRIPTOR}{held}"


def forget(held: int) -> None:
    """End what :func:`name_of` handed out for ``held``."""
    _NAMED.discard(held)


def is_named(directory: str | Path | None) -> bool:
    """Whether ``directory`` is a path :func:`name_of` handed out and has not taken
    back, or a path under one."""
    return directory is not None and _named(directory) is not None


def _named(directory: str | Path) -> tuple[int, list[str]] | None:
    """The descriptor a path under ``_BY_DESCRIPTOR`` names, and the entries below
    it; ``None`` for any other path, and for one stepping out with ``..``."""
    text = os.fspath(directory)
    rest = text.removeprefix(_BY_DESCRIPTOR)
    if rest == text:
        return None
    number, _, below = rest.partition("/")
    if not (number.isascii() and number.isdigit()) or int(number) not in _NAMED:
        return None
    entries = [entry for entry in below.split("/") if entry not in ("", ".")]
    if ".." in entries:
        return None
    return int(number), entries


def hold_dir(directory: str | Path) -> int:
    """``directory`` open, not followed where it is a link; the caller closes it.

    A path :func:`name_of` handed out is a copy of the descriptor it names: the
    path itself is a link to it, which opening without following would refuse. A
    path under one is opened an entry at a time from there, none followed.
    """
    named = _named(directory)
    if named is None:
        return os.open(directory, _DIRECTORY)
    number, entries = named
    held = os.dup(number)
    try:
        for entry in entries:
            below = os.open(entry, _DIRECTORY, dir_fd=held)
            os.close(held)
            held = below
    except BaseException:
        os.close(held)
        raise
    return held


@contextmanager
def held_dir(directory: str | Path) -> Iterator[int]:
    """:func:`hold_dir` for the length of a ``with`` block."""
    held = hold_dir(directory)
    try:
        yield held
    finally:
        os.close(held)


def _one_entry(name: str) -> None:
    if name in ("", ".", "..") or "/" in name or "\0" in name:
        raise ValueError(f"{name!r} is not the name of one file")


def create(held: int, name: str, mode: int = _AS_OPEN_MAKES) -> BinaryIO:
    """``name`` made new in the held directory, open to write.

    Raises ``ValueError`` where ``name`` is not one entry's name.
    """
    _one_entry(name)
    made = os.open(name, _NEW_FILE, mode, dir_fd=held)
    try:
        return os.fdopen(made, "wb")
    except BaseException:
        os.close(made)
        raise


def open_to_append(held: int, name: str) -> TextIO:
    """``name`` in the held directory open to append, made where it is missing.

    Never truncated, so a file another process holds open keeps what it has, and
    not opened through a link at the name. Anything but a plain file there is
    refused with an ``OSError``, without waiting: a pipe opened to write waits for
    a reader, and one with a reader would take the writes.
    """
    _one_entry(name)
    # Made exclusively, then opened where it is there, rather than in one open
    # that may make it: through a directory descriptor, some systems answer
    # ENOENT to the second of two processes making the one name at once.
    while True:
        try:
            made = os.open(name, _NEW_FILE | os.O_APPEND, _AS_OPEN_MAKES, dir_fd=held)
            break
        except FileExistsError:
            pass
        try:
            # Not waited on: a pipe with no reader is refused at once (ENXIO).
            made = os.open(name, _APPEND | os.O_NONBLOCK, dir_fd=held)
            break
        except FileNotFoundError:
            continue  # removed between the two: made again
    try:
        if not stat.S_ISREG(os.fstat(made).st_mode):
            raise OSError(errno.EINVAL, f"{name!r} is not a plain file to append to")
        os.set_blocking(made, True)
        return os.fdopen(made, "a")
    except BaseException:
        os.close(made)
        raise


def write_new(held: int, name: str, data: bytes, mode: int = _AS_OPEN_MAKES) -> None:
    """Write ``data`` as ``name``, made new in the held directory.

    Nothing of it is left where the write fails once the file is made, at the
    close too, where what was buffered is written; where it cannot be made,
    whatever is at the name is left as it was.
    """
    made = create(held, name, mode)
    try:
        with made as written:
            written.write(data)
    except BaseException:
        os.unlink(name, dir_fd=held)
        raise


def copy_new(source: str | Path, held: int, name: str) -> None:
    """Copy the plain file at ``source`` as ``name``, made new in the held directory.

    ``source`` is read only where it is a plain file, not through a link at it
    and not from a pipe that could be waited on for ever (``ValueError``); the
    directories above it are followed, so a caller that reads from a place
    others can write checks it first. Nothing of the copy is left where it
    fails once the file is made.
    """
    with open_plain(source) as reader:
        made = create(held, name)
        try:
            with made as written:
                shutil.copyfileobj(reader, written)
        except BaseException:
            os.unlink(name, dir_fd=held)
            raise


def replace(held: int, name: str, data: bytes, mode: int = _AS_OPEN_MAKES) -> None:
    """Write ``data`` as ``name`` in the held directory, in place of the file or link there.

    Written whole under a name made for this write and then renamed onto
    ``name``, so a reader finds the earlier file or this one, never half of
    either, and a link at ``name`` is replaced rather than written through. The
    name made for it is new to each write: made exclusively, a name two writers
    shared would refuse the second, and one a crash left behind every write
    after it.
    """
    _one_entry(name)
    kept = os.fsencode(name)[:_NAME_KEPT].decode("utf-8", "ignore")
    staged = f".{kept}.{uuid.uuid4().hex}.writing"
    write_new(held, staged, data, mode)
    try:
        os.replace(staged, name, src_dir_fd=held, dst_dir_fd=held)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(staged, dir_fd=held)
        raise
