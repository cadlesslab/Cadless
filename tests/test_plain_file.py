"""Opening a file a build wrote: plain files only, no links, no waiting."""

from __future__ import annotations

import os

import pytest

from cadless.plain_file import open_plain


def test_a_plain_file_is_opened_to_read(tmp_path):
    (tmp_path / "m.stl").write_bytes(b"mesh")

    with open_plain(tmp_path / "m.stl") as held:
        assert held.read() == b"mesh"


def test_a_link_is_refused_by_name(tmp_path):
    (tmp_path / "real.stl").write_bytes(b"mesh")
    (tmp_path / "m.stl").symlink_to(tmp_path / "real.stl")

    with pytest.raises(ValueError, match="^m.stl is a link, not a plain file$"):
        open_plain(tmp_path / "m.stl")


@pytest.mark.parametrize("make", ["directory", "fifo"])
def test_what_is_not_a_plain_file_is_refused_without_waiting(tmp_path, make, not_waited_on):
    path = tmp_path / "m.stl"
    if make == "directory":
        path.mkdir()
    else:
        os.mkfifo(path)

    with not_waited_on(), pytest.raises(ValueError, match="^m.stl is not a plain file$"):
        open_plain(path)


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="counts this process's open files")
def test_a_file_refused_once_opened_is_left_closed(tmp_path, not_waited_on):
    os.mkfifo(tmp_path / "m.stl")
    before = set(os.listdir("/proc/self/fd"))

    with not_waited_on(), pytest.raises(ValueError):
        open_plain(tmp_path / "m.stl")

    assert set(os.listdir("/proc/self/fd")) - before == set()


def test_a_file_that_cannot_be_opened_raises_what_its_open_raised(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_plain(tmp_path / "m.stl")
