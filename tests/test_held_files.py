"""Writing the engine's own files into a held directory, never through a link."""

from __future__ import annotations

import errno
import os

import pytest

from cadless import held_files
from cadless.held_files import copy_new, create, held_dir, open_to_append, replace, write_new


@pytest.fixture
def secret(tmp_path):
    kept = tmp_path / "secret"
    kept.write_bytes(b"kept")
    return kept


def test_a_directory_that_is_a_link_is_not_held(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linked").symlink_to(real)

    with pytest.raises(OSError):
        with held_dir(tmp_path / "linked"):
            pass


def test_a_new_file_is_not_written_through_a_link_at_its_name(tmp_path, secret):
    (tmp_path / "name").symlink_to(secret)

    with held_dir(tmp_path) as held, pytest.raises(FileExistsError):
        write_new(held, "name", b"written")

    assert secret.read_bytes() == b"kept"
    assert (tmp_path / "name").is_symlink()


def test_a_new_file_that_fails_to_be_written_is_not_left(tmp_path):
    with held_dir(tmp_path) as held, pytest.raises(TypeError):
        write_new(held, "name", "not bytes")

    assert list(tmp_path.iterdir()) == []


def test_a_copy_is_not_written_through_a_link_at_its_name(tmp_path, secret):
    source = tmp_path / "source"
    source.write_bytes(b"copied")
    (tmp_path / "name").symlink_to(secret)

    with held_dir(tmp_path) as held, pytest.raises(FileExistsError):
        copy_new(source, held, "name")

    assert secret.read_bytes() == b"kept"


def test_a_copy_holds_the_source_s_bytes(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"copied")

    with held_dir(tmp_path) as held:
        copy_new(source, held, "name")

    assert (tmp_path / "name").read_bytes() == b"copied"


def test_a_file_written_over_takes_the_place_of_a_link_at_its_name(tmp_path, secret):
    (tmp_path / "name").symlink_to(secret)

    with held_dir(tmp_path) as held:
        replace(held, "name", b"written")

    assert secret.read_bytes() == b"kept"
    assert not (tmp_path / "name").is_symlink()
    assert (tmp_path / "name").read_bytes() == b"written"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["name", "secret"]


def test_a_file_that_cannot_be_put_in_place_leaves_nothing_beside_it(tmp_path):
    (tmp_path / "name").mkdir()
    (tmp_path / "name" / "inside").write_bytes(b"")

    with held_dir(tmp_path) as held, pytest.raises(OSError):
        replace(held, "name", b"written")

    assert [p.name for p in tmp_path.iterdir()] == ["name"]


def _full_at_close(monkeypatch):
    """Every file made fails as it is closed, as one does when the disk fills
    under what was buffered."""
    made = held_files.create

    class _FullAtClose:
        def __init__(self, written):
            self.written = written

        def __enter__(self):
            return self.written

        def __exit__(self, *exc):
            self.written.close()
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(held_files, "create", lambda *a: _FullAtClose(made(*a)))


@pytest.mark.parametrize("how", ["write_new", "copy_new", "replace"])
def test_a_file_that_fails_as_it_is_closed_is_not_left(tmp_path, monkeypatch, how):
    source = tmp_path / "source"
    source.write_bytes(b"copied")
    into = tmp_path / "into"
    into.mkdir()
    _full_at_close(monkeypatch)

    with held_dir(into) as held, pytest.raises(OSError, match="No space"):
        if how == "write_new":
            write_new(held, "name", b"written")
        elif how == "copy_new":
            copy_new(source, held, "name")
        else:
            replace(held, "name", b"written")

    assert list(into.iterdir()) == []


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\0b"])
def test_a_name_that_is_not_one_entry_is_refused(tmp_path, name):
    with held_dir(tmp_path) as held:
        with pytest.raises(ValueError, match="not the name of one file"):
            create(held, name)
        with pytest.raises(ValueError, match="not the name of one file"):
            replace(held, name, b"written")

    assert list(tmp_path.iterdir()) == []


def test_a_copy_is_not_read_through_a_link_at_its_source(tmp_path, secret):
    (tmp_path / "source").symlink_to(secret)
    into = tmp_path / "into"
    into.mkdir()

    with held_dir(into) as held, pytest.raises(ValueError, match="is a link"):
        copy_new(tmp_path / "source", held, "name")

    assert list(into.iterdir()) == []


def test_a_file_written_over_is_made_with_the_mode_asked_for(tmp_path):
    with held_dir(tmp_path) as held:
        replace(held, "name", b"written", 0o600)

    assert (tmp_path / "name").stat().st_mode & 0o777 == 0o600


def test_two_writers_of_one_name_do_not_meet_at_the_name_each_writes_first(tmp_path, monkeypatch):
    """Where nothing orders them, the second writer runs whole while the first
    has written and not yet renamed: neither refuses the other."""
    written = held_files.write_new
    others = []

    def and_another_writer(held, name, data, mode=0o644):
        written(held, name, data, mode)
        if not others:
            others.append(name)
            replace(held, "name", b"second")

    monkeypatch.setattr(held_files, "write_new", and_another_writer)

    with held_dir(tmp_path) as held:
        replace(held, "name", b"first")

    assert [p.name for p in tmp_path.iterdir()] == ["name"]
    assert (tmp_path / "name").read_bytes() == b"first"


def test_a_file_opened_to_append_is_not_opened_through_a_link(tmp_path):
    (tmp_path / "name").symlink_to(tmp_path / "elsewhere")

    with held_dir(tmp_path) as held, pytest.raises(OSError):
        open_to_append(held, "name")

    assert not (tmp_path / "elsewhere").exists()


@pytest.mark.parametrize("readers", [0, 1], ids=["no reader", "a reader"])
def test_a_pipe_at_the_name_is_refused_rather_than_waited_on_or_written(
    tmp_path, not_waited_on, readers
):
    os.mkfifo(tmp_path / "name")
    reader = os.open(tmp_path / "name", os.O_RDONLY | os.O_NONBLOCK) if readers else None
    try:
        with not_waited_on(), held_dir(tmp_path) as held, pytest.raises(OSError):
            open_to_append(held, "name")
    finally:
        if reader is not None:
            os.close(reader)


def test_a_file_opened_to_append_keeps_what_it_holds(tmp_path):
    (tmp_path / "name").write_text("held")

    with held_dir(tmp_path) as held, open_to_append(held, "name"):
        pass

    assert (tmp_path / "name").read_text() == "held"


def test_a_file_is_made_as_open_makes_one(tmp_path):
    """The umask decides, so a group the directory lets in can still write it."""
    before = os.umask(0o002)
    try:
        with held_dir(tmp_path) as held:
            write_new(held, "made", b"x")
    finally:
        os.umask(before)

    assert (tmp_path / "made").stat().st_mode & 0o777 == 0o664


@pytest.mark.parametrize("name", ["\u00e9" * 127, "a" + "\u00e9" * 127, "\u4e2d" * 85])
def test_the_longest_name_the_system_allows_is_written_over(tmp_path, name):
    (tmp_path / name).write_bytes(b"earlier")
    with held_dir(tmp_path) as held:
        replace(held, name, b"x")

    assert [p.name for p in tmp_path.iterdir()] == [name]
    assert (tmp_path / name).read_bytes() == b"x"


def test_a_file_to_append_to_removed_as_it_is_opened_is_made_again(tmp_path, monkeypatch):
    real_open, seen = os.open, []

    def removed_once(path, flags, *args, **kwargs):
        if path != "lock":
            return real_open(path, flags, *args, **kwargs)
        seen.append(flags)
        if len(seen) == 1:
            raise FileExistsError(errno.EEXIST, "made by another")
        if len(seen) == 2:
            raise FileNotFoundError(errno.ENOENT, "removed by another")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(held_files.os, "open", removed_once)
    with held_dir(tmp_path) as held, open_to_append(held, "lock") as handle:
        handle.write("x")

    assert (tmp_path / "lock").read_text() == "x"


def test_a_name_taken_back_is_no_longer_taken_as_held(tmp_path):
    held = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    name = held_files.name_of(held)
    held_files.forget(held)
    try:
        assert not held_files.is_named(name)
        assert not held_files.is_named(f"{name}/1")
    finally:
        os.close(held)
