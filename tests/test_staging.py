"""Taking a delegated build's files out of staging (ADR-0011 rule 1)."""

import contextlib
import os
import sys
import types
from pathlib import Path

import pytest

from cadless import staging
from cadless.staging import (
    StagingRefused,
    build_file,
    copy_file,
    hold,
    open_run,
    remove_run,
    take_run,
)

_CAP = 1024


@pytest.fixture
def run(tmp_path):
    """A fresh staging directory for one build, and the run directory it is taken into."""
    return open_run(tmp_path / "staging"), tmp_path / "run"


def _take(run_dir, dest, **caps):
    return take_run(
        run_dir,
        dest,
        **({"cap": _CAP, "solid_cap": _CAP, "max_files": 100, "max_bytes": 100 * _CAP} | caps),
    )


def _write(path, data=b"solid"):
    path.write_bytes(data)
    return path


_INTO = ["a path", "a held directory"]


@contextlib.contextmanager
def _handed(dest, into):
    """``dest`` as a take is handed it: its path, or a descriptor of it held open."""
    if into == "a path":
        yield dest
        return
    dest.mkdir(exist_ok=True)
    held = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield held
    finally:
        os.close(held)


def test_a_build_s_files_are_copied_and_named(run):
    run_dir, dest = run
    for name in ("model_p0.stl", "model_p1.stl", "assembly.glb"):
        _write(run_dir / name, name.encode())

    taken = _take(run_dir, dest)

    assert taken == {"model_p0.stl", "model_p1.stl", "assembly.glb"}
    assert {path.name: path.read_bytes() for path in dest.iterdir()} == {
        name: name.encode() for name in taken
    }


def test_names_a_build_does_not_write_are_left(run):
    run_dir, dest = run
    _write(run_dir / "model.step")
    for name in ("notes.txt", "model_p01.stl", "model_p٣.stl", "model.exe", "assembly.json"):
        _write(run_dir / name)

    assert _take(run_dir, dest) == {"model.step"}
    assert [path.name for path in dest.iterdir()] == ["model.step"]


@pytest.mark.parametrize(
    "name, taken",
    [
        ("model.stl", True),
        ("model_p0.glb", True),
        ("model_p12.obj", True),
        ("assembly.step", True),
        ("solid.brep", True),
        ("leaf_0.brep", True),
        ("leaf_12.brep", True),
        ("leaf_01.brep", False),
        ("leaf_.brep", False),
        ("leaf_x.brep", False),
        ("leaf_1.stl", False),
        ("leaf_1", False),
        ("lod1.glb", True),
        ("lod2.glb", True),
        ("lod3.glb", False),
        ("lod01.glb", False),
        ("lod1.stl", False),
        ("model.brep", False),
        ("model_p.stl", False),
        ("model_p007.stl", False),
        ("model_p1\n.stl", False),
        ("model_p1.json", False),
        ("solid_0.glb", True),
        ("solid_12.step", True),
        ("solid_01.glb", False),
        ("solid_.step", False),
        ("solid_1.stl", False),
    ],
)
def test_build_file_takes_only_the_writer_s_own_spelling(name, taken):
    assert build_file(name) is taken


def test_a_link_planted_under_a_fixed_name_is_refused_not_followed(run, tmp_path):
    run_dir, dest = run
    secret = _write(tmp_path / "settings.json", b"api keys")
    (run_dir / "model.stl").symlink_to(secret)

    with pytest.raises(StagingRefused, match="model.stl is not a plain file"):
        _take(run_dir, dest)
    assert not dest.exists() or not any(dest.iterdir())


def test_a_file_swapped_for_a_link_after_it_was_checked_is_refused(run, tmp_path, monkeypatch):
    run_dir, dest = run
    secret = _write(tmp_path / "settings.json", b"api keys")
    _write(run_dir / "model.stl")
    check = staging._check

    def swapped_once_checked(found, name, cap):
        check(found, name, cap)
        if (run_dir / name).is_file() and not (run_dir / name).is_symlink():
            (run_dir / name).unlink()
            (run_dir / name).symlink_to(secret)

    monkeypatch.setattr(staging, "_check", swapped_once_checked)

    with pytest.raises(StagingRefused, match="model.stl was replaced by a link"):
        _take(run_dir, dest)
    assert not (dest / "model.stl").exists()


def test_a_file_gone_between_listing_and_checking_is_refused(run, monkeypatch):
    run_dir, dest = run
    _write(run_dir / "model.stl")
    scandir = os.scandir

    @contextlib.contextmanager
    def listed_with_one_gone(directory):
        with scandir(directory) as entries:
            yield [*entries, types.SimpleNamespace(name="model.step")]

    monkeypatch.setattr(staging.os, "scandir", listed_with_one_gone)

    with pytest.raises(StagingRefused, match="model.step was removed while it was taken"):
        _take(run_dir, dest)
    assert not dest.exists()


def test_a_run_directory_replaced_by_a_link_is_refused(run, tmp_path):
    run_dir, dest = run
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _write(elsewhere / "model.stl")
    run_dir.rmdir()
    run_dir.symlink_to(elsewhere)

    with pytest.raises(StagingRefused, match="could not be opened"):
        _take(run_dir, dest)
    assert not dest.exists()


def test_a_run_directory_that_is_gone_is_refused(run):
    run_dir, dest = run
    run_dir.rmdir()

    with pytest.raises(StagingRefused, match="gone"):
        _take(run_dir, dest)


def test_a_file_with_a_second_link_is_refused(run, tmp_path):
    # A hard link into the run directory would let the copy read a file the
    # build was never given, without a symbolic link to show it.
    run_dir, dest = run
    other = _write(tmp_path / "another-runs-model.stl")
    os.link(other, run_dir / "model.stl")

    with pytest.raises(StagingRefused, match="another link"):
        _take(run_dir, dest)


def test_a_file_past_the_cap_is_refused(run):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"x" * (_CAP + 1))

    with pytest.raises(StagingRefused, match=f"{_CAP + 1} bytes, past the cap of {_CAP}"):
        _take(run_dir, dest)


@pytest.mark.parametrize("read", ["copy_file", "digest_file", "read_file"])
def test_a_directory_under_a_file_s_name_is_refused_and_closed(tmp_path, read):
    """A directory planted under the name opens as a file does; it is refused as not a
    plain file, and the descriptor opened on it closed, however often it is planted."""
    held_dir = tmp_path / "held"
    (held_dir / "solid.brep").mkdir(parents=True)
    (tmp_path / "dest").mkdir()
    held = os.open(held_dir, os.O_RDONLY | os.O_DIRECTORY)
    args = (tmp_path / "dest",) if read == "copy_file" else ()
    try:
        before = len(os.listdir("/proc/self/fd"))
        for _ in range(20):
            with pytest.raises(StagingRefused, match="not a plain file"):
                getattr(staging, read)(held, "solid.brep", *args, _CAP)
        assert len(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(held)


def test_a_file_at_the_cap_is_taken(run):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"x" * _CAP)

    assert _take(run_dir, dest) == {"model.stl"}


@pytest.mark.parametrize("make", ["directory", "fifo"])
def test_anything_but_a_plain_file_under_a_fixed_name_is_refused(run, make):
    run_dir, dest = run
    if make == "directory":
        (run_dir / "model.stl").mkdir()
    else:
        os.mkfifo(run_dir / "model.stl")

    with pytest.raises(StagingRefused, match="not a plain file"):
        _take(run_dir, dest)


def test_a_refused_run_leaves_the_run_directory_as_it_was(run):
    run_dir, dest = run
    dest.mkdir()
    _write(dest / "model_p0.stl", b"earlier")
    _write(run_dir / "model.stl")
    (run_dir / "model.glb").symlink_to(run_dir / "model.stl")

    with pytest.raises(StagingRefused):
        _take(run_dir, dest)
    assert [path.name for path in dest.iterdir()] == ["model_p0.stl"]


def test_an_earlier_build_s_files_are_cleared_and_the_api_s_own_kept(run):
    run_dir, dest = run
    dest.mkdir()
    earlier = ("model_p0.stl", "model_p1.stl", "model_p2.stl", "model_p01.glb", "assembly.step")
    solids = (
        "solid.brep",
        "solid_0.brep",
        "solid_07.brep",
        "kit.json",
        "leaf_0.brep",
        "leaf_07.brep",
    )
    for name in (*earlier, *solids, "lod1.glb", "lod2.glb"):
        _write(dest / name, b"earlier")
    for name in ("assembly.json", "guide_f0.png"):
        _write(dest / name, b"the api's own")
    _write(run_dir / "model.stl", b"this build")

    _take(run_dir, dest)

    assert {path.name: path.read_bytes() for path in dest.iterdir()} == {
        "model.stl": b"this build",
        "assembly.json": b"the api's own",
        "guide_f0.png": b"the api's own",
    }


def test_a_run_taken_into_a_held_directory_is_taken_there_wherever_its_path_now_leads(
    run, tmp_path
):
    """Handed a directory held open, everything is done through it: its path since
    swapped for another directory holding another earlier build's files, that one is
    left as it was, and the earlier files cleared and the build's written are the held
    one's."""
    run_dir, dest = run
    dest.mkdir()
    _write(dest / "model_p0.stl", b"earlier")
    _write(run_dir / "model.stl", b"this build")
    held = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        dest.rename(tmp_path / "moved")
        dest.mkdir()
        _write(dest / "model_p1.stl", b"another's")

        assert _take(run_dir, held) == {"model.stl"}
    finally:
        os.close(held)

    assert {p.name: p.read_bytes() for p in (tmp_path / "moved").iterdir()} == {
        "model.stl": b"this build"
    }
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == {"model_p1.stl": b"another's"}


def test_a_build_s_solid_is_taken_last_with_its_files(run):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"this build")
    _write(run_dir / "solid.brep", b"its solid")

    assert _take(run_dir, dest) == {"model.stl", "solid.brep"}
    assert (dest / "solid.brep").read_bytes() == b"its solid"


@pytest.mark.parametrize(
    "caps",
    [
        {"max_bytes": len(b"this build") + len(b"its solid, too large") - 1},
        {"max_files": 1},
        {"cap": len(b"this build")},
        {"solid_cap": len(b"its solid, too large") - 1},
    ],
    ids=[
        "past-what-the-files-leave-in-all",
        "past-the-file-count",
        "past-a-file-s-cap",
        "past-what-the-store-takes",
    ],
)
def test_a_solid_past_what_the_caps_leave_is_left_and_the_build_taken(run, caps):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"this build")
    _write(run_dir / "solid.brep", b"its solid, too large")

    assert _take(run_dir, dest, **caps) == {"model.stl"}
    assert [path.name for path in dest.iterdir()] == ["model.stl"]


#: What a file taken only with others is written beside, so that its own
#: failure is what leaves the set.
_TAKEN_WITH = {"solid_0.brep": "kit.json", "kit.json": "solid_0.brep"}


@pytest.mark.parametrize("extra", ["solid.brep", "leaf_0.brep", "solid_0.brep", "kit.json"])
def test_a_solid_that_cannot_be_copied_is_left_and_the_build_taken(run, monkeypatch, extra):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"this build")
    _write(run_dir / extra, b"its solid")
    if extra in _TAKEN_WITH:
        _write(run_dir / _TAKEN_WITH[extra], b"taken with it")
    copy = staging.copy_file

    def disk_full(held, name, into, cap):
        if name == extra:
            raise OSError(28, "No space left on device")
        return copy(held, name, into, cap)

    monkeypatch.setattr(staging, "copy_file", disk_full)

    assert _take(run_dir, dest) == {"model.stl"}
    assert [path.name for path in dest.iterdir()] == ["model.stl"]


@pytest.mark.parametrize("extra", ["solid.brep", "leaf_0.brep", "solid_0.brep", "kit.json"])
def test_a_solid_that_is_a_link_is_left_and_the_build_taken(run, extra):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"this build")
    (run_dir / extra).symlink_to(run_dir / "model.stl")
    if extra in _TAKEN_WITH:
        _write(run_dir / _TAKEN_WITH[extra], b"taken with it")

    assert _take(run_dir, dest) == {"model.stl"}
    assert [path.name for path in dest.iterdir()] == ["model.stl"]


def _laid_out(run_dir, *solids: bytes, kit: bytes = b'{"parts": []}'):
    """A build of several parts' files in ``run_dir``: its export, its solids and its layout."""
    _write(run_dir / "model_p0.stl", b"this build")
    for n, data in enumerate(solids):
        _write(run_dir / f"solid_{n}.brep", data)
    if kit is not None:
        _write(run_dir / "kit.json", kit)


def test_a_build_s_part_solids_are_taken_last_with_its_layout_outside_its_count(run):
    run_dir, dest = run
    _laid_out(run_dir, b"solid 0", b"solid 1")

    assert _take(run_dir, dest, max_files=1) == {
        "model_p0.stl",
        "solid_0.brep",
        "solid_1.brep",
        "kit.json",
    }
    assert (dest / "solid_1.brep").read_bytes() == b"solid 1"


@pytest.mark.parametrize(
    "caps",
    [
        {"max_bytes": len(b"this build") + len(b"solid 0") + len(b"solid 1, too large") - 1},
        {"cap": len(b"this build")},
    ],
    ids=["past-what-the-files-leave-in-all", "past-a-file-s-cap"],
)
@pytest.mark.parametrize("into", _INTO)
def test_part_solids_are_taken_all_or_none(run, caps, into):
    # A build is stored part by part only whole: a part missing would store a
    # tree with a hole in it. Those copied before it are removed again from the
    # directory taken into, held open or not.
    run_dir, dest = run
    _laid_out(run_dir, b"solid 0", b"solid 1, too large", kit=b"{}")

    with _handed(dest, into) as handed:
        assert _take(run_dir, handed, **caps) == {"model_p0.stl"}
    assert [path.name for path in dest.iterdir()] == ["model_p0.stl"]


def test_a_layout_past_what_the_caps_leave_leaves_its_solids_too(run):
    run_dir, dest = run
    _laid_out(run_dir, b"solid 0", b"solid 1", kit=b"a layout too large")

    assert _take(run_dir, dest, cap=len(b"this build")) == {"model_p0.stl"}


def test_a_leaf_past_what_the_store_takes_is_left_and_one_at_it_taken(run):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"this build")
    _write(run_dir / "leaf_0.brep", b"a leaf, too large")
    _write(run_dir / "leaf_1.brep", b"a leaf")

    assert _take(run_dir, dest, solid_cap=len(b"a leaf")) == {"model.stl", "leaf_1.brep"}


def test_part_solids_and_a_layout_each_at_its_reader_s_cap_are_taken(run, monkeypatch):
    run_dir, dest = run
    monkeypatch.setattr(staging, "MAX_LAYOUT_BYTES", len(b"{}"))
    _laid_out(run_dir, b"solid 0", b"solid 1", kit=b"{}")

    assert _take(run_dir, dest, solid_cap=len(b"solid 0")) == {
        "model_p0.stl",
        "solid_0.brep",
        "solid_1.brep",
        "kit.json",
    }


def test_a_layout_past_what_its_reader_takes_is_never_copied(run, monkeypatch):
    run_dir, dest = run
    monkeypatch.setattr(staging, "MAX_LAYOUT_BYTES", len(b"{}"))
    _laid_out(run_dir, b"solid 0", kit=b"{ }")

    assert _take(run_dir, dest) == {"model_p0.stl"}


def test_a_part_solid_past_what_the_store_takes_is_never_copied(run):
    run_dir, dest = run
    _laid_out(run_dir, b"solid 0", b"solid 1, too large", kit=b"{}")

    assert _take(run_dir, dest, solid_cap=len(b"solid 0")) == {"model_p0.stl"}


@pytest.mark.parametrize(
    "left",
    [
        {"solids": (b"solid 0",), "kit": None},
        {"solids": (), "kit": b"{}"},
    ],
    ids=["solids-with-no-layout", "a-layout-with-no-solids"],
)
def test_part_solids_and_their_layout_are_taken_only_together(run, left):
    run_dir, dest = run
    _laid_out(run_dir, *left["solids"], kit=left["kit"])

    assert _take(run_dir, dest) == {"model_p0.stl"}


def test_part_solids_numbered_with_a_gap_are_left(run):
    run_dir, dest = run
    _laid_out(run_dir)
    for n in (0, 2):
        _write(run_dir / f"solid_{n}.brep", f"solid {n}".encode())

    assert _take(run_dir, dest) == {"model_p0.stl"}


def test_a_part_solid_spelled_otherwise_than_the_writer_spells_it_is_not_taken(run):
    run_dir, dest = run
    _laid_out(run_dir)
    _write(run_dir / "solid_00.brep", b"solid 0")

    assert _take(run_dir, dest) == {"model_p0.stl"}


def test_a_closure_takes_no_part_solid(run):
    run_dir, dest = run
    _write(run_dir / "leaf_0.brep", b"leaf 0")
    _write(run_dir / "solid_0.brep", b"solid 0")
    _write(run_dir / "kit.json", b"{}")

    assert _take(run_dir, dest, leaves_only=True) == {"leaf_0.brep"}


def test_a_closure_takes_its_leaves_however_many_part_solids_lie_beside_them(run, monkeypatch):
    # Part solids are no closure's to take, so none of them counts against it.
    run_dir, dest = run
    monkeypatch.setattr(staging, "MAX_PARTS", 2)
    _write(run_dir / "leaf_0.brep", b"leaf 0")
    for n in (0, 1, 2):
        _write(run_dir / f"solid_{n}.brep", b"a part solid")

    assert _take(run_dir, dest, leaves_only=True) == {"leaf_0.brep"}


def test_a_closure_s_leaves_are_taken_outside_the_count_of_its_files(run):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"this build")
    for n in (0, 1, 2):
        _write(run_dir / f"leaf_{n}.brep", f"leaf {n}".encode())

    assert _take(run_dir, dest, max_files=1) == {
        "model.stl",
        "leaf_0.brep",
        "leaf_1.brep",
        "leaf_2.brep",
    }
    assert (dest / "leaf_2.brep").read_bytes() == b"leaf 2"


def test_each_leaf_is_taken_within_the_bytes_the_files_before_it_leave(run):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"this build")
    _write(run_dir / "leaf_0.brep", b"fits")
    _write(run_dir / "leaf_1.brep", b"does not fit")
    _write(run_dir / "leaf_2.brep", b"fits")
    _write(run_dir / "leaf_3.brep", b"left")

    taken = _take(run_dir, dest, max_bytes=len(b"this build") + 2 * len(b"fits"))

    assert taken == {"model.stl", "leaf_0.brep", "leaf_2.brep"}
    assert sorted(path.name for path in dest.iterdir()) == sorted(taken)


def test_more_leaves_than_a_closure_can_have_refuse_the_run(run, monkeypatch):
    # No closure sends more solids than a build has parts, so more leaves than
    # that were written by something else.
    run_dir, dest = run
    monkeypatch.setattr(staging, "MAX_PARTS", 2)
    _write(run_dir / "model.stl", b"this build")
    for n in (0, 1, 2):
        _write(run_dir / f"leaf_{n}.brep")

    with pytest.raises(StagingRefused, match="leaves past the cap of 2"):
        _take(run_dir, dest)
    assert not dest.exists()


@pytest.mark.parametrize(("count", "refused"), [(2, False), (3, True)])
def test_more_part_solids_than_a_build_has_parts_refuse_the_run(run, monkeypatch, count, refused):
    # Empty files pass every cap on bytes, so their number is all that holds them.
    run_dir, dest = run
    monkeypatch.setattr(staging, "MAX_PARTS", 2)
    _write(run_dir / "model.stl", b"this build")
    _write(run_dir / "kit.json", b"[]")
    for n in range(count):
        _write(run_dir / f"solid_{n}.brep")

    if refused:
        with pytest.raises(StagingRefused, match="part solids past the cap of 2"):
            _take(run_dir, dest)
        assert not dest.exists()
    else:
        _take(run_dir, dest)
        assert (dest / f"solid_{count - 1}.brep").exists()


def test_open_run_makes_a_fresh_directory_at_its_real_path(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "linked").symlink_to(real)

    first = open_run(tmp_path / "linked")
    second = open_run(tmp_path / "linked")

    assert first != second
    assert first.parent == real and not any(first.iterdir())


def test_remove_run_removes_a_directory_or_the_link_that_replaced_it(run, tmp_path):
    run_dir, _ = run
    _write(run_dir / "model.stl")
    remove_run(run_dir)
    assert not run_dir.exists()

    kept = tmp_path / "kept"
    kept.mkdir()
    _write(kept / "model.stl")
    run_dir.symlink_to(kept)
    remove_run(run_dir)
    assert not run_dir.is_symlink() and (kept / "model.stl").exists()

    remove_run(run_dir)  # already gone: nothing to do


def _unbuild(run_dir):
    """Take a chain of ``deeper`` directories down level by level, whatever is left of it.

    The test's own clean-up, independent of the code under test: left behind,
    such a tree is one no later session's temporary-directory clean-up can
    remove.
    """
    if not run_dir.exists():
        return
    level, depth = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY), 0
    while "deeper" in os.listdir(level):
        inner = os.open("deeper", os.O_RDONLY | os.O_DIRECTORY, dir_fd=level)
        os.close(level)
        level, depth = inner, depth + 1
    for _ in range(depth):
        outer = os.open("..", os.O_RDONLY | os.O_DIRECTORY, dir_fd=level)
        os.close(level)
        level = outer
        os.rmdir("deeper", dir_fd=level)
    os.close(level)


def test_remove_run_removes_a_tree_deeper_than_a_path_can_name(run):
    # Deeper than the interpreter recurses and longer than a path may be, and
    # made one level at a time by descriptor, as a build can make it.
    run_dir, _ = run
    level = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
    for _ in range(1500):
        os.mkdir("deeper", dir_fd=level)
        inner = os.open("deeper", os.O_RDONLY | os.O_DIRECTORY, dir_fd=level)
        os.close(level)
        level = inner
    os.close(level)

    try:
        remove_run(run_dir)
        assert not run_dir.exists()
    finally:
        _unbuild(run_dir)


@pytest.mark.skipif(sys.platform != "linux", reason="O_PATH and /proc/self/fd are Linux's")
def test_remove_run_removes_what_the_build_made_unreadable(run):
    run_dir, _ = run
    locked = run_dir / "locked"
    locked.mkdir()
    _write(locked / "model.stl")
    locked.chmod(0)

    remove_run(run_dir)

    assert not run_dir.exists()


def test_remove_run_logs_what_it_could_not_remove(run, monkeypatch, caplog):
    run_dir, _ = run

    def refuse(path):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(staging, "_remove_tree", refuse)
    remove_run(run_dir)
    assert "could not remove the staging directory" in caplog.text


# --- refusals once a file is open ---------------------------------------------


def _before_each_copy(monkeypatch, then):
    copy = staging.copy_file

    def wrapped(held, name, dest, cap):
        then(name)
        return copy(held, name, dest, cap)

    monkeypatch.setattr(staging, "copy_file", wrapped)


def test_a_file_removed_after_it_was_checked_is_refused(run, monkeypatch):
    run_dir, dest = run
    _write(run_dir / "model.stl")
    _before_each_copy(monkeypatch, lambda name: (run_dir / name).unlink())

    with pytest.raises(StagingRefused, match="removed while it was taken"):
        _take(run_dir, dest)


def test_a_file_given_a_second_link_after_it_was_checked_is_refused_once_open(
    run, monkeypatch, tmp_path
):
    run_dir, dest = run
    _write(run_dir / "model.stl")
    _before_each_copy(monkeypatch, lambda name: os.link(run_dir / name, tmp_path / "second"))

    with pytest.raises(StagingRefused, match="another link"):
        _take(run_dir, dest)
    assert not (dest / "model.stl").exists()


def test_a_file_that_grows_past_the_cap_while_it_is_read_is_refused_and_not_kept(run, monkeypatch):
    run_dir, dest = run
    _write(run_dir / "model.stl", b"x" * _CAP)
    check, checks = staging._check, []

    def grows_once_open(found, name, cap):
        check(found, name, cap)
        checks.append(name)
        if len(checks) == 2:  # the look once it is open
            with open(run_dir / name, "ab") as more:
                more.write(b"x")

    monkeypatch.setattr(staging, "_check", grows_once_open)

    with pytest.raises(StagingRefused, match="grew past the cap"):
        _take(run_dir, dest)
    assert not (dest / "model.stl").exists()


_ROOT = pytest.mark.skipif(os.geteuid() == 0, reason="root reads what is unreadable")


@_ROOT
def test_a_file_the_build_made_unreadable_is_refused(run):
    run_dir, dest = run
    _write(run_dir / "model.stl").chmod(0)

    with pytest.raises(StagingRefused, match="could not be read"):
        _take(run_dir, dest)


@_ROOT
def test_a_run_directory_the_build_made_unsearchable_is_refused(run):
    run_dir, dest = run
    _write(run_dir / "model.stl")
    run_dir.chmod(0o400)
    try:
        with pytest.raises(StagingRefused, match="could not be read"):
            _take(run_dir, dest)
    finally:
        run_dir.chmod(0o700)


# --- how much one build is taken with -----------------------------------------


def test_a_build_that_leaves_more_files_than_the_cap_is_refused_before_any_is_copied(run):
    run_dir, dest = run
    for number in range(3):
        _write(run_dir / f"model_p{number}.stl")

    with pytest.raises(StagingRefused, match="files past the cap of 2"):
        _take(run_dir, dest, max_files=2)
    assert not dest.exists()


def test_a_build_that_leaves_more_bytes_than_the_cap_in_all_is_refused_before_any_is_copied(run):
    run_dir, dest = run
    for number in range(3):
        _write(run_dir / f"model_p{number}.stl", b"x" * 10)

    with pytest.raises(StagingRefused, match="30 bytes, past the cap of 25"):
        _take(run_dir, dest, max_bytes=25)
    assert not dest.exists()


@pytest.mark.parametrize("into", _INTO)
def test_a_build_whose_files_grow_past_the_cap_in_all_while_taken_is_refused(
    run, monkeypatch, into
):
    # What was copied before the refusal is removed again from the directory
    # taken into, held open or not.
    run_dir, dest = run
    for number in range(2):
        _write(run_dir / f"model_p{number}.stl", b"x" * 10)

    def grow_the_last(name):
        if name == "model_p1.stl":
            with open(run_dir / name, "ab") as more:
                more.write(b"x" * 10)

    _before_each_copy(monkeypatch, grow_the_last)

    with (
        _handed(dest, into) as handed,
        pytest.raises(StagingRefused, match="past the cap of 25 in all"),
    ):
        _take(run_dir, handed, max_bytes=25)
    assert list(dest.iterdir()) == []


# --- the names a build writes ---------------------------------------------------


@pytest.mark.parametrize("total", [1, 2, 11])
def test_every_name_the_writer_gives_a_part_is_one_taken(total):
    from cadless.artifact_kinds import PART_KINDS
    from cadless.exporters import part_name

    for index in range(total):
        for kind in PART_KINDS:
            assert build_file(f"{part_name(index, total)}.{kind}")


# --- removing a run that may still be written -------------------------------


def test_remove_run_stops_where_a_directory_it_entered_was_moved_out_of_the_run(
    run, monkeypatch, caplog
):
    run_dir, _ = run
    root = run_dir.parent
    other = root / "another-run"
    other.mkdir()
    _write(other / "model.stl")
    (run_dir / "a" / "b").mkdir(parents=True)
    _write(run_dir / "a" / "b" / "model.stl")
    enter = staging._enter

    def moved_once_entered(name, dir_fd=None):
        held = enter(name, dir_fd)
        if name == "b":
            # As a build still running can: up into staging, under the same name.
            os.rename(run_dir / "a" / "b", root / "b")
        return held

    monkeypatch.setattr(staging, "_enter", moved_once_entered)

    remove_run(run_dir)

    assert (other / "model.stl").read_bytes() == b"solid"
    assert run_dir.is_dir()
    assert "could not remove the staging directory" in caplog.text


def test_remove_run_leaves_an_unreadable_directory_where_the_host_has_no_o_path(
    run, monkeypatch, caplog
):
    run_dir, _ = run
    locked = run_dir / "locked"
    locked.mkdir()
    locked.chmod(0)
    monkeypatch.delattr(os, "O_PATH", raising=False)
    try:
        remove_run(run_dir)

        assert locked.is_dir()
        assert "could not remove the staging directory" in caplog.text
    finally:
        locked.chmod(0o700)


def test_remove_run_leaves_no_descriptor_open_where_a_directory_cannot_be_made_its_own(
    run, monkeypatch
):
    run_dir, _ = run
    (run_dir / "below").mkdir()

    def refused(held, mode):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "fchmod", refused)
    open_before = len(os.listdir("/proc/self/fd"))

    remove_run(run_dir)

    assert len(os.listdir("/proc/self/fd")) == open_before


def _written(directory, name, data):
    held = staging.hold(directory)
    try:
        staging.write_file(held, name, data)
    finally:
        os.close(held)


def test_a_file_written_into_a_held_directory_holds_what_was_written(tmp_path):
    _written(tmp_path, "assembly.json", b"{}")

    assert (tmp_path / "assembly.json").read_bytes() == b"{}"


@pytest.mark.parametrize("left", ["link", "file"])
def test_a_name_already_taken_is_refused_rather_than_written_through_or_into(tmp_path, left):
    target = tmp_path / "target"
    target.write_bytes(b"untouched")
    export = tmp_path / "export"
    export.mkdir()
    if left == "link":
        (export / "assembly.json").symlink_to(target)
    else:
        (export / "assembly.json").write_bytes(b"untouched")

    with pytest.raises(StagingRefused):
        _written(export, "assembly.json", b"written")

    assert (export / "assembly.json").read_bytes() == b"untouched"


def test_a_write_that_fails_leaves_nothing_under_its_name(tmp_path):
    with pytest.raises(TypeError):
        _written(tmp_path, "assembly.json", object())

    assert not os.path.lexists(tmp_path / "assembly.json")


def test_a_destination_replaced_by_a_link_is_not_copied_into(tmp_path):
    run, elsewhere = tmp_path / "run", tmp_path / "elsewhere"
    run.mkdir()
    elsewhere.mkdir()
    (run / "model.stl").write_bytes(b"solid")
    (tmp_path / "dest").symlink_to(elsewhere)
    held = hold(run)
    try:
        with pytest.raises(OSError):
            copy_file(held, "model.stl", tmp_path / "dest", 1024)
    finally:
        os.close(held)

    assert list(elsewhere.iterdir()) == []


def test_a_destination_replaced_by_a_link_has_nothing_cleared_from_where_it_points(tmp_path):
    run, elsewhere = tmp_path / "run", tmp_path / "elsewhere"
    run.mkdir()
    elsewhere.mkdir()
    (run / "model.stl").write_bytes(b"solid")
    (elsewhere / "model.stl").write_bytes(b"earlier")
    (tmp_path / "dest").symlink_to(elsewhere)

    with pytest.raises(OSError):
        _take(run, tmp_path / "dest")

    assert (elsewhere / "model.stl").read_bytes() == b"earlier"


def test_a_destination_swapped_for_a_link_while_taking_has_nothing_taken_back_where_it_points(
    tmp_path, monkeypatch
):
    run, elsewhere = tmp_path / "run", tmp_path / "elsewhere"
    run.mkdir()
    elsewhere.mkdir()
    for name in ("model.stl", "model.step"):
        (run / name).write_bytes(b"solid")
        (elsewhere / name).write_bytes(b"not this build's")
    real_copy, copies = staging.copy_file, []

    def copy_then_swap(held, name, into, cap):
        if copies:
            dest = tmp_path / "dest"
            dest.rename(tmp_path / "moved")
            dest.symlink_to(elsewhere)
            raise StagingRefused("refused once the destination moved")
        copies.append(name)
        return real_copy(held, name, into, cap)

    monkeypatch.setattr(staging, "copy_file", copy_then_swap)

    with pytest.raises(StagingRefused):
        _take(run, tmp_path / "dest")

    assert {p.name: p.read_bytes() for p in elsewhere.iterdir()} == {
        "model.stl": b"not this build's",
        "model.step": b"not this build's",
    }


def test_part_solids_go_where_dest_was_held_when_a_link_is_swapped_in_for_it(
    run, tmp_path, monkeypatch
):
    run_dir, dest = run
    _laid_out(run_dir, b"solid 0", b"solid 1", kit=b"{}")
    moved, elsewhere = tmp_path / "moved", tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "solid_0.brep").write_bytes(b"not this build's")
    real_copy = staging.copy_file

    def swap_on_second_part(held, name, into, cap):
        if name == "solid_1.brep":
            dest.rename(moved)
            dest.symlink_to(elsewhere)
        return real_copy(held, name, into, cap)

    monkeypatch.setattr(staging, "copy_file", swap_on_second_part)

    taken = _take(run_dir, dest)

    assert {"solid_0.brep", "solid_1.brep", "kit.json"} <= taken
    assert [p.name for p in elsewhere.iterdir()] == ["solid_0.brep"]
    assert (elsewhere / "solid_0.brep").read_bytes() == b"not this build's"
    assert {p.name for p in moved.iterdir()} == set(taken)


def test_a_link_swapped_in_above_dest_before_the_first_copy_takes_none_of_the_files(
    tmp_path, monkeypatch
):
    run, base, other = tmp_path / "run", tmp_path / "base", tmp_path / "other"
    run.mkdir()
    (base / "dest").mkdir(parents=True)
    (other / "dest").mkdir(parents=True)
    for name in ("model.stl", "model.step"):
        (run / name).write_bytes(b"solid")
    real_copy, copies = staging.copy_file, []

    def swap_above_then_refuse(held, name, into, cap):
        copies.append(name)
        if len(copies) == 1:
            base.rename(tmp_path / "moved")
            base.symlink_to(other)
            return real_copy(held, name, into, cap)
        raise StagingRefused("refused after the swap")

    monkeypatch.setattr(staging, "copy_file", swap_above_then_refuse)

    with pytest.raises(StagingRefused):
        _take(run, base / "dest")

    assert list((other / "dest").iterdir()) == []
    assert list((tmp_path / "moved" / "dest").iterdir()) == []


def test_a_link_swapped_in_above_dest_as_it_is_held_has_nothing_cleared_or_taken_there(
    tmp_path, monkeypatch
):
    run, base, other = tmp_path / "run", tmp_path / "base", tmp_path / "other"
    run.mkdir()
    (base / "dest").mkdir(parents=True)
    (other / "dest").mkdir(parents=True)
    (run / "model.stl").write_bytes(b"solid")
    (run / "solid.brep").write_bytes(b"brep")
    (base / "dest" / "model.stl").write_bytes(b"an earlier build's")
    (other / "dest" / "model.stl").write_bytes(b"not this build's")
    real_hold = staging.hold_dir

    def hold_then_swap(directory):
        held = real_hold(directory)
        if Path(directory) == base / "dest" and not base.is_symlink():
            base.rename(tmp_path / "moved")
            base.symlink_to(other)
        return held

    monkeypatch.setattr(staging, "hold_dir", hold_then_swap)

    _take(run, base / "dest")

    assert {p.name: p.read_bytes() for p in (other / "dest").iterdir()} == {
        "model.stl": b"not this build's"
    }
    assert {p.name: p.read_bytes() for p in (tmp_path / "moved" / "dest").iterdir()} == {
        "model.stl": b"solid",
        "solid.brep": b"brep",
    }
