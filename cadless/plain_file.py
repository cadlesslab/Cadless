"""Opening a file a build wrote, to read it.

A name in an export directory is the built code's to choose, and only a plain
file holds a mesh, so nothing else there is read: a link would read whatever it
points at, and a pipe or a device could be waited on, or read, for ever.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path
from typing import BinaryIO


def open_plain(path: str | Path) -> BinaryIO:
    """``path`` open to read, if it is a plain file.

    Opened without waiting, and refused where ``path`` itself is a link (a link
    among the directories above it is still followed). Raises ``ValueError``,
    naming the file by its name alone, for a link or for anything but a plain
    file; any other failure to open it is the :class:`OSError` it raised.
    """
    name = Path(path).name
    try:
        held = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{name} is a link, not a plain file") from None
        raise
    try:
        if not stat.S_ISREG(os.fstat(held).st_mode):
            raise ValueError(f"{name} is not a plain file")
        return os.fdopen(held, "rb")
    except BaseException:
        os.close(held)
        raise
