"""The solid store: each built solid kept once, under the key the engine computes."""

import asyncio
import base64
import concurrent.futures
import contextlib
import datetime
import errno
import fcntl
import hashlib
import io
import json
import logging
import os
import shutil
import sqlite3
import stat
import sys
import threading
import time
from pathlib import Path

import aiosqlite
import pytest

import cadless.store
from cadless import solid_store
from cadless.assembly_check import CheckRequest
from cadless.config import Settings, settings
from cadless.item_key import ItemKeyError, helpers_called, leaf_key, toolchain_identity
from cadless.solid_store import (
    LEVELS,
    Measured,
    Measurement,
    Mesh,
    Placed,
    SolidRefused,
    SolidStore,
    collect,
    complete_solid,
    each_on_the_worker,
    on_the_worker,
    retire_solid,
    store_solid,
)
from cadless.store import Store
from cadless.worker import ExecResult

BOX = 'params = {"w": 10.0, "n": 2}\nresult = Box(params["w"], 1, 1)\n'
PARAMS = {"w": 10.0, "n": 2}
TYPES = {"w": "float", "n": "int"}
TOOLCHAIN = toolchain_identity(helpers_called(BOX))
KEY = leaf_key(BOX, PARAMS, TYPES, TOOLCHAIN)
_CAP = 1024
#: What the stand-in measurer says of every solid: these tests' solids are not
#: the kernel's bytes, so nothing could measure them.
_FACTS = Measured(6.0, (1.0, 2.0, 3.0), True)


#: The deflections each stand-in level is described with.
_CUTS = ((0.1, 0.1), (0.8, 0.5), (2.0, 1.0))


def _write_in(held, name, data):
    """``data`` written as ``name`` in the directory ``held`` holds open, as a measurement
    writes into the directory the store hands it."""
    with open(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=held), "wb") as out:
        out.write(data)


def _meshes(solid, into):
    """Meshes as a measurement leaves them: every level, each a byte shorter than the one
    before, and each of its own solid, so an entry's meshes are seen to be its solid's."""
    made = []
    for level, (file, (linear, angular)) in enumerate(zip(LEVELS, _CUTS, strict=True)):
        _write_in(into, file, solid + b"#" * (len(LEVELS) - level))
        made.append(Mesh(level, file, linear, angular, len(LEVELS) - level, "stand-in"))
    return tuple(made)


def _meshing(measure):
    """``measure``, which says what was measured of a solid, as a measurement meshing it too."""

    def measured(solid, into):
        facts = measure(solid)
        return Measurement(facts, _meshes(solid, into)) if isinstance(facts, Measured) else facts

    return measured


_measure = _meshing(lambda solid: _FACTS)


@pytest.fixture
def solids(tmp_path):
    data = tmp_path / "data"
    return SolidStore(
        data / "solids", staging_root=data / "worker-staging", cap=_CAP, measure=_measure
    )


@pytest.fixture
def store(tmp_path):
    made = Store(db_path=tmp_path / "data" / "db.sqlite", artifacts_dir=tmp_path / "data" / "a")
    asyncio.run(made.init())
    return made


def _source(path, files):
    path.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (path / name).write_bytes(data)
    return path


def _put(solids, source, **changes):
    """Put ``source`` as built on the toolchain the store keys its recipe with, unless
    ``built_on`` is given."""
    asked = {"recipe": BOX, "params": PARAMS, "types": TYPES} | changes
    built_on = solids.toolchain(helpers_called(asked["recipe"]))
    return solids.put(source, **({"built_on": built_on} | asked))


def _held(solids, key=KEY):
    entry = solids.entry(key)
    return None if entry is None else {p.name: p.read_bytes() for p in entry.iterdir()}


def _left_incoming(solids):
    incoming = solids.root / ".incoming"
    return sorted(p.name for p in incoming.iterdir()) if incoming.exists() else []


def test_a_solid_is_stored_under_the_key_the_engine_computes(solids, tmp_path):
    source = _source(tmp_path / "src", {"solid.brep": b"brep"})

    stored = _put(solids, source)

    assert stored.key == KEY
    assert stored.created
    assert _held(solids)["solid.brep"] == b"brep"


def test_an_entry_holds_its_solid_and_the_meshes_measured_of_it(solids, tmp_path):
    stored = _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))

    held = _held(solids)
    assert {f.name: f.bytes for f in stored.files} == {
        "solid.brep": 4,
        "model.glb": 7,
        "lod1.glb": 6,
        "lod2.glb": 5,
    }
    assert held["lod1.glb"] == b"brep##"
    assert [(mesh.level, mesh.file) for mesh in stored.meshes] == list(enumerate(LEVELS))


def test_a_build_s_own_meshes_beside_its_solid_are_left(solids, tmp_path):
    # At the export scale of the build, which no key names: the entry's are the
    # measurement's, of the store's own copy.
    source = _source(
        tmp_path / "src",
        {"solid.brep": b"brep", "model.glb": b"the build's", "model.step": b"the build's"},
    )

    _put(solids, source)

    held = _held(solids)
    assert held["model.glb"] == b"brep###"
    assert "model.step" not in held


def test_another_param_value_is_another_entry(solids, tmp_path):
    source = _source(tmp_path / "src", {"solid.brep": b"brep"})

    other = _put(solids, source, params={"w": 11.0, "n": 2})

    assert other.key != KEY
    assert solids.entry(KEY) is None and solids.entry(other.key) is not None


def test_held_reads_an_entry_s_solid_and_what_was_measured_of_it(solids, tmp_path):
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))

    assert solids.held(KEY, 100) == (b"brep", _FACTS)


def test_held_reads_no_entry_as_none(solids):
    assert solids.held(KEY, 100) is None


def test_a_solid_held_past_the_cap_is_refused_unread(solids, tmp_path, monkeypatch):
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))

    def read(*args):
        raise AssertionError("a solid past the cap was read")

    monkeypatch.setattr(solid_store.staging, "read_file", read)
    with pytest.raises(SolidRefused, match="is 4 bytes, past the cap of 3"):
        solids.held(KEY, 3)


@pytest.mark.parametrize(
    "damage",
    [
        "other-bytes",
        "a-link",
        "no-record",
        "a-record-failing-to-be-read",
        "a-record-nested-past-the-parser-s-depth",
        "a-record-past-its-cap",
    ],
)
def test_an_entry_that_cannot_be_read_is_held_as_none(
    solids, tmp_path, damage, caplog, monkeypatch
):
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    entry = solids.entry(KEY)
    if damage == "other-bytes":
        (entry / "solid.brep").write_bytes(b"BREP")
    elif damage == "a-link":
        (tmp_path / "elsewhere").write_bytes(b"brep")
        (entry / "solid.brep").unlink()
        (entry / "solid.brep").symlink_to(tmp_path / "elsewhere")
    elif damage == "no-record":
        (entry / "meta.json").unlink()
    elif damage == "a-record-nested-past-the-parser-s-depth":
        (entry / "meta.json").write_text("[" * 50_000, encoding="utf-8")
    elif damage == "a-record-past-its-cap":
        # Sound but for its size, which no put writes: cut short where the read
        # stops, it would still parse.
        with (entry / "meta.json").open("a", encoding="utf-8") as record:
            record.write(" " * 70_000)
    else:
        opened = os.open

        def failing_on_the_record(path, *args, **kwargs):
            if Path(path).name == "meta.json":
                raise OSError(errno.EIO, "Input/output error")
            return opened(path, *args, **kwargs)

        monkeypatch.setattr(solid_store.os, "open", failing_on_the_record)

    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        assert solids.held(KEY, 100) is None
    assert KEY in caplog.text


def test_a_second_put_of_the_same_leaf_keeps_the_first(solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first", "model.glb": b"glb"}))

    again = _put(solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert not again.created
    assert _held(solids)["solid.brep"] == b"first"
    assert {f.name for f in again.files} == {"solid.brep", *LEVELS}
    assert _left_incoming(solids) == []


def test_a_second_build_giving_another_solid_is_logged(solids, tmp_path, caplog):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first"}))

    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert "gave a different solid" in caplog.text


def test_the_same_solid_stored_again_is_not_logged(solids, tmp_path, caplog):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"same"}))

    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"same"}))

    assert caplog.text == ""


def test_a_put_of_a_key_already_stored_copies_and_measures_nothing(solids, tmp_path, monkeypatch):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first"}))
    measured, copied = [], []
    copy = solid_store.staging.copy_file
    monkeypatch.setattr(solids, "measure", _meshing(lambda solid: measured.append(solid) or _FACTS))
    monkeypatch.setattr(
        solid_store.staging, "copy_file", lambda *args: copied.append(args[1]) or copy(*args)
    )

    again = _put(solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert not again.created
    assert measured == [] and copied == []
    assert _left_incoming(solids) == []


def test_a_put_of_a_key_already_stored_still_needs_a_solid(solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first"}))

    with pytest.raises(SolidRefused, match="no solid.brep"):
        _put(solids, _source(tmp_path / "b", {"model.step": b"step"}))


def test_of_concurrent_puts_of_one_leaf_exactly_one_is_kept_whole(solids, tmp_path):
    writers = 8
    sources = [_source(tmp_path / f"s{i}", {"solid.brep": b"brep%d" % i}) for i in range(writers)]
    start = threading.Barrier(writers)
    results = [None] * writers

    def measure(solid):
        # Each writer's solid measures apart, so a writer that lost the race
        # and answered with its own facts rather than the winner's is seen.
        return Measured(1.0 + int(solid.removeprefix(b"brep")), (9.0, 9.0, 9.0), True)

    solids.measure = _meshing(measure)

    def write(i):
        start.wait()
        results[i] = _put(solids, sources[i])

    threads = [threading.Thread(target=write, args=(i,)) for i in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(result.created for result in results) == 1
    held = _held(solids)
    winner = held["solid.brep"].removeprefix(b"brep")
    assert held["model.glb"] == b"brep" + winner + b"###"
    assert {result.files for result in results} == {results[0].files}
    assert {result.measured.volume for result in results} == {1.0 + int(winner)}
    assert _left_incoming(solids) == []


def test_a_writer_that_loses_the_rename_answers_with_the_winner_s_facts(solids, tmp_path):
    won, lost = Measured(2.0, (9.0, 9.0, 9.0), True), Measured(3.0, (9.0, 9.0, 9.0), True)

    def measure(_solid):
        # Another writer puts the key while this one is still measuring, so
        # this one finds the entry in place only when it renames.
        solids.measure = _meshing(lambda _other: won)
        _put(solids, _source(tmp_path / "winner", {"solid.brep": b"winner"}))
        return lost

    solids.measure = _meshing(measure)
    stored = _put(solids, _source(tmp_path / "loser", {"solid.brep": b"loser"}))

    assert not stored.created
    assert stored.measured == won
    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"winner"


def test_nothing_is_stored_without_a_solid(solids, tmp_path):
    with pytest.raises(SolidRefused, match="no solid.brep"):
        _put(solids, _source(tmp_path / "src", {"model.step": b"step"}))

    assert solids.entry(KEY) is None
    assert _left_incoming(solids) == []


def test_names_the_store_does_not_hold_are_left(solids, tmp_path):
    source = _source(tmp_path / "src", {"solid.brep": b"b", "notes.txt": b"n", "model.stl": b"s"})

    _put(solids, source)

    assert set(_held(solids)) == {"solid.brep", "meta.json", *LEVELS}


def test_a_link_under_a_fixed_name_is_refused_not_followed(solids, tmp_path):
    secret = tmp_path / "settings.json"
    secret.write_bytes(b"api keys")
    source = _source(tmp_path / "src", {})
    (source / "solid.brep").symlink_to(secret)

    with pytest.raises(SolidRefused, match="not a plain file"):
        _put(solids, source)

    assert solids.entry(KEY) is None


def test_a_file_with_a_second_link_is_refused(solids, tmp_path):
    source = _source(tmp_path / "src", {"solid.brep": b"b"})
    os.link(source / "solid.brep", tmp_path / "elsewhere")

    with pytest.raises(SolidRefused, match="another link"):
        _put(solids, source)

    assert solids.entry(KEY) is None


def test_a_file_past_the_cap_is_refused(solids, tmp_path):
    source = _source(tmp_path / "src", {"solid.brep": b"x" * (_CAP + 1)})

    with pytest.raises(SolidRefused, match="past the cap"):
        _put(solids, source)

    assert solids.entry(KEY) is None
    assert _left_incoming(solids) == []


def _held_to(solid_cap, tmp_path, measure=_measure):
    data = tmp_path / "data"
    return SolidStore(
        data / "solids",
        staging_root=data / "worker-staging",
        cap=_CAP,
        solid_cap=solid_cap,
        measure=measure,
    )


def test_a_solid_past_the_solid_cap_is_refused_before_it_is_measured(tmp_path):
    measured = []
    solids = _held_to(4, tmp_path, lambda solid, into: measured.append(solid))

    with pytest.raises(SolidRefused, match="past the cap of 4"):
        _put(solids, _source(tmp_path / "src", {"solid.brep": b"12345"}))

    assert measured == []
    assert solids.entry(KEY) is None
    assert _left_incoming(solids) == []


def test_a_solid_past_the_solid_cap_is_refused_where_its_key_is_already_stored(tmp_path):
    solids = _held_to(4, tmp_path)
    _put(solids, _source(tmp_path / "first", {"solid.brep": b"1234"}))

    with pytest.raises(SolidRefused, match="past the cap of 4"):
        _put(solids, _source(tmp_path / "second", {"solid.brep": b"12345"}))


def test_a_solid_that_grows_past_the_solid_cap_once_checked_is_refused(tmp_path, monkeypatch):
    # Held to the cap where it is copied as well as where it is looked at, so a
    # solid written to between the two is still held to it.
    measured = []
    solids = _held_to(4, tmp_path, lambda solid, into: measured.append(solid))
    source = _source(tmp_path / "src", {"solid.brep": b"1234"})
    checked = solid_store.staging.check_held

    def checked_then_grown(held, names, cap):
        size = checked(held, names, cap)
        if list(names) == ["solid.brep"]:
            with open(source / "solid.brep", "ab") as solid:
                solid.write(b"56")
        return size

    monkeypatch.setattr(solid_store.staging, "check_held", checked_then_grown)

    with pytest.raises(SolidRefused, match="past the cap of 4"):
        _put(solids, source)

    assert measured == []


def test_a_solid_cap_past_the_store_s_own_cap_holds_the_solid_to_the_lower(tmp_path):
    measured = []
    data = tmp_path / "data"
    solids = SolidStore(
        data / "solids",
        staging_root=data / "worker-staging",
        cap=4,
        solid_cap=_CAP,
        measure=lambda solid, into: measured.append(solid),
    )

    with pytest.raises(SolidRefused, match="solid.brep is 5 bytes, past the cap of 4"):
        _put(solids, _source(tmp_path / "src", {"solid.brep": b"12345"}))

    assert measured == []


def test_meshes_past_the_solid_cap_are_held_to_the_store_s_own_cap(tmp_path):
    # The stand-in meshes are each a few bytes longer than the solid they are of.
    solids = _held_to(4, tmp_path)

    _put(solids, _source(tmp_path / "src", {"solid.brep": b"1234"}))

    held = _held(solids)
    assert all(len(held[file]) > 4 for file in LEVELS)


def test_the_store_for_the_settings_holds_a_solid_to_what_a_measurement_may_send(tmp_path):
    cfg = _no_worker(data_dir=tmp_path / "data", worker_measure_max_bytes=4)

    with pytest.raises(SolidRefused, match="past the cap of 4"):
        _put(SolidStore.for_settings(cfg), _source(tmp_path / "src", {"solid.brep": b"12345"}))


def test_a_source_directory_that_is_a_link_is_refused(solids, tmp_path):
    real = _source(tmp_path / "real", {"solid.brep": b"b"})
    (tmp_path / "src").symlink_to(real)

    with pytest.raises(SolidRefused, match="could not be opened"):
        _put(solids, tmp_path / "src")

    assert solids.entry(KEY) is None


def _in_staging(tmp_path):
    staged = tmp_path / "data" / "worker-staging"
    return _source(staged / "run", {"solid.brep": b"b"})


def _through_a_link_to_staging(tmp_path):
    (tmp_path / "via").symlink_to(_in_staging(tmp_path).parent)
    return tmp_path / "via" / "run"


def _out_through_a_link_in_staging(tmp_path):
    # Written by the build in its own run directory, pointing at another project.
    elsewhere = _source(tmp_path / "data" / "a" / "other-project" / "p1", {"solid.brep": b"b"})
    run = _in_staging(tmp_path)
    (run / "parts").symlink_to(elsewhere.parent)
    return run / "parts" / "p1"


def _out_through_dot_dot(tmp_path):
    _source(tmp_path / "data" / "copy", {"solid.brep": b"b"})
    return _in_staging(tmp_path) / ".." / ".." / "copy"


def _at_a_link_in_it_from_a_link_outside(tmp_path):
    # The outer link is written outside staging; the one it points at, by the build.
    builds = _out_through_a_link_in_staging(tmp_path).parent
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "at-builds-link").symlink_to(builds)
    return tmp_path / "api" / "at-builds-link" / "p1"


def _at_a_link_in_it_from_a_relative_link_outside(tmp_path):
    builds = _out_through_a_link_in_staging(tmp_path).parent
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "at-builds-link").symlink_to(os.path.relpath(builds, tmp_path / "api"))
    return tmp_path / "api" / "at-builds-link" / "p1"


def _into_it_through_dot_dot(tmp_path):
    (tmp_path / "data" / "copy").mkdir(parents=True)
    _in_staging(tmp_path)
    return tmp_path / "data" / "copy" / ".." / "worker-staging" / "run"


def _in_staging_written_from_two_slashes(tmp_path):
    # POSIX keeps a leading "//" as a root of its own spelling; the kernel reads "/".
    return Path("/" + str(_in_staging(tmp_path)))


def _at_a_link_in_it_from_a_link_outside_written_from_two_slashes(tmp_path):
    builds = _out_through_a_link_in_staging(tmp_path).parent
    (tmp_path / "api").mkdir()
    (tmp_path / "api" / "at-builds-link").symlink_to("/" + str(builds))
    return tmp_path / "api" / "at-builds-link" / "p1"


_STAGED_WAYS = {
    "in staging": _in_staging,
    "through a link to it": _through_a_link_to_staging,
    "out through a link in it": _out_through_a_link_in_staging,
    "out through '..'": _out_through_dot_dot,
    "into it through '..'": _into_it_through_dot_dot,
    "at a link in it, from a link outside": _at_a_link_in_it_from_a_link_outside,
    "at a link in it, from a relative link outside": _at_a_link_in_it_from_a_relative_link_outside,
    "in staging, written from '//'": _in_staging_written_from_two_slashes,
    "at a link in it, from a link outside to '//'": (
        _at_a_link_in_it_from_a_link_outside_written_from_two_slashes
    ),
}


@pytest.mark.parametrize("way", list(_STAGED_WAYS))
def test_a_source_whose_way_passes_through_staging_is_refused_not_read(solids, tmp_path, way):
    source = _STAGED_WAYS[way](tmp_path)

    with pytest.raises(SolidRefused, match="the worker's staging"):
        _put(solids, source)

    assert solids.entry(KEY) is None
    assert _left_incoming(solids) == []


def test_a_source_in_staging_is_refused_where_its_key_is_already_stored(
    solids, tmp_path, monkeypatch
):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    read, digest = [], solid_store.staging.digest_file
    monkeypatch.setattr(
        solid_store.staging, "digest_file", lambda *args: read.append(args) or digest(*args)
    )

    with pytest.raises(SolidRefused, match="the worker's staging"):
        _put(solids, _in_staging(tmp_path))

    assert read == []


def test_a_relative_source_in_staging_is_refused(solids, tmp_path, monkeypatch):
    monkeypatch.chdir(_in_staging(tmp_path).parent)

    with pytest.raises(SolidRefused, match="the worker's staging"):
        _put(solids, Path("run"))


def test_a_source_in_staging_configured_through_a_link_is_refused(tmp_path):
    data = tmp_path / "data"
    (data / "worker-staging").mkdir(parents=True)
    (data / "staging").symlink_to(data / "worker-staging")
    solids = SolidStore(data / "solids", staging_root=data / "staging", cap=_CAP, measure=_measure)

    with pytest.raises(SolidRefused, match="the worker's staging"):
        _put(solids, _in_staging(tmp_path))


@pytest.mark.parametrize("way", ["through a link loop", "through a name not there"])
def test_a_source_that_cannot_be_resolved_is_refused(solids, tmp_path, way):
    if way == "through a link loop":
        (tmp_path / "loop").symlink_to(tmp_path / "loop")
    hop = "loop" if way == "through a link loop" else "gone"

    with pytest.raises(SolidRefused, match="could not be resolved"):
        _put(solids, tmp_path / hop / "s")


def test_a_source_re_pointed_into_staging_as_it_is_opened_is_refused(solids, tmp_path, monkeypatch):
    staged = tmp_path / "data" / "worker-staging"
    _source(staged / "planted" / "s", {"solid.brep": b"planted"})
    _source(tmp_path / "copy" / "s", {"solid.brep": b"b"})
    (tmp_path / "via").symlink_to(tmp_path / "copy")
    hold = solid_store.staging.hold

    def re_pointed_as_it_is_opened(directory):
        (tmp_path / "via").unlink()
        (tmp_path / "via").symlink_to(staged / "planted")
        return hold(directory)

    monkeypatch.setattr(solid_store.staging, "hold", re_pointed_as_it_is_opened)

    with pytest.raises(SolidRefused, match="while it was opened"):
        _put(solids, tmp_path / "via" / "s")

    assert solids.entry(KEY) is None


def test_a_recipe_the_key_library_refuses_is_not_stored(solids, tmp_path):
    with pytest.raises(ItemKeyError):
        _put(
            solids,
            _source(tmp_path / "src", {"solid.brep": b"b"}),
            params={"w": 10.0},
            types={"w": "float"},
        )

    assert not solids.root.exists() or list(solids.root.iterdir()) == []


@pytest.mark.parametrize(
    "root, staged",
    [
        ("data/staging/solids", "data/staging"),
        ("data", "data/staging"),
        ("data/solids", "data/solids"),
    ],
    ids=["inside staging", "holding staging", "the same directory"],
)
def test_a_store_overlapping_staging_is_refused(tmp_path, root, staged):
    with pytest.raises(SolidRefused, match="overlaps"):
        SolidStore(tmp_path / root, staging_root=tmp_path / staged, cap=_CAP, measure=_measure)


def test_a_store_reaching_staging_through_a_link_is_refused(tmp_path):
    (tmp_path / "staging").mkdir()
    (tmp_path / "solids").symlink_to(tmp_path / "staging")

    with pytest.raises(SolidRefused, match="overlaps"):
        SolidStore(
            tmp_path / "solids", staging_root=tmp_path / "staging", cap=_CAP, measure=_measure
        )


@pytest.mark.parametrize("key", ["../" + "a" * 61, "A" * 64, "ab", "a" * 65, 7])
def test_what_is_not_a_key_names_no_entry(solids, key):
    with pytest.raises(SolidRefused, match="is not a key"):
        solids.entry(key)


def test_a_retired_key_is_gone_and_can_be_stored_again(solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"recalled"}))

    assert solids.retire(KEY)

    assert solids.entry(KEY) is None
    again = _put(solids, _source(tmp_path / "b", {"solid.brep": b"rebuilt"}))
    assert again.created and _held(solids)["solid.brep"] == b"rebuilt"


def test_retiring_a_key_not_stored_says_so(solids):
    assert not solids.retire(KEY)


def test_a_retired_key_is_gone_even_where_removing_it_is_cut_short(solids, tmp_path, monkeypatch):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"recalled"}))
    monkeypatch.setattr(solid_store, "_discard", lambda path, **at: None)

    solids.retire(KEY)

    assert solids.entry(KEY) is None
    (set_aside,) = (solids.root / ".retired").iterdir()
    assert (set_aside / "solid.brep").read_bytes() == b"recalled"


def test_an_entry_that_is_a_link_is_not_read_as_one(solids, tmp_path):
    elsewhere = _source(tmp_path / "elsewhere", {"solid.brep": b"planted"})
    (solids.root / KEY[:2]).mkdir(parents=True)
    (solids.root / KEY[:2] / KEY).symlink_to(elsewhere)

    assert solids.entry(KEY) is None


def test_an_empty_directory_at_a_key_is_no_entry_and_the_put_takes_its_place(solids, tmp_path):
    (solids.root / KEY[:2] / KEY).mkdir(parents=True)

    stored = _put(solids, _source(tmp_path / "a", {"solid.brep": b"brep"}))

    assert stored.created
    assert stored.measured == _FACTS
    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"brep"


def test_an_entry_whose_record_cannot_be_read_is_refused_not_trusted(solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first"}))
    (solids.entry(KEY) / "meta.json").write_text("{", encoding="utf-8")

    with pytest.raises(SolidRefused, match="cannot be read"):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"second"}))


def _recorded(entry, change):
    meta = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
    change(meta)
    (entry / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _named_beside(entry, name, data):
    (entry / name).write_bytes(data)
    _recorded(
        entry,
        lambda meta: meta["files"].update(
            {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}}
        ),
    )


def _glb_linked(entry):
    elsewhere = entry.with_name("elsewhere.glb")
    elsewhere.write_bytes((entry / "model.glb").read_bytes())
    (entry / "model.glb").unlink()
    (entry / "model.glb").symlink_to(elsewhere)


def _glb_made_a_directory(entry):
    (entry / "model.glb").unlink()
    (entry / "model.glb").mkdir()
    size = (entry / "model.glb").stat().st_size
    _recorded(entry, lambda meta: meta["files"]["model.glb"].update(bytes=size))


def _record_linked(entry):
    elsewhere = entry.with_name("elsewhere.json")
    (entry / "meta.json").rename(elsewhere)
    (entry / "meta.json").symlink_to(elsewhere)


def _record_made_a_directory(entry):
    (entry / "meta.json").unlink()
    (entry / "meta.json").mkdir()


# Each damages one thing an entry is checked for, leaving every other check met.
_DAMAGE = {
    "record gone": lambda e: (e / "meta.json").unlink(),
    "record now a directory": _record_made_a_directory,
    "record now a link": _record_linked,
    "solid changed in place": lambda e: (e / "solid.brep").write_bytes(b"FIRST"),
    "record states another size": lambda e: _recorded(
        e, lambda m: m["files"]["solid.brep"].update(bytes=4)
    ),
    "a file it names gone": lambda e: (e / "model.glb").unlink(),
    "a file it names now a link": _glb_linked,
    "a file it names now a directory": _glb_made_a_directory,
    "record of another key": lambda e: _recorded(e, lambda m: m.update(key="c" * 64)),
    "record naming a file no entry holds": lambda e: _named_beside(e, "notes.txt", b"n"),
    "record with no solid": lambda e: _recorded(e, lambda m: m["files"].pop("solid.brep")),
    "a coarser mesh changed in place": lambda e: (e / "lod2.glb").write_bytes(b"other"),
    "record of a mesh that is not a level's": lambda e: _recorded(
        e, lambda m: m["meshes"][1].update(mesher="a;b")
    ),
}


@pytest.mark.parametrize("damage", list(_DAMAGE))
def test_an_entry_not_as_its_record_states_is_refused_not_trusted(solids, tmp_path, damage):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first", "model.glb": b"glb"}))
    _DAMAGE[damage](solids.entry(KEY))

    with pytest.raises(SolidRefused):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"first", "model.glb": b"glb"}))
    assert _left_incoming(solids) == []


# ---- with the database --------------------------------------------------


def _store_solid(store, solids, source, recipe=BOX):
    return asyncio.run(
        store_solid(
            store,
            solids,
            source,
            recipe=recipe,
            params=PARAMS,
            types=TYPES,
            built_on=toolchain_identity(helpers_called(recipe)),
        )
    )


def _solid_row(node):
    (blob,) = [b for b in node.blobs if b.kind == "brep"]
    return blob


def test_a_stored_solid_is_recorded_with_its_files(store, solids, tmp_path):
    stored = _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"brep"}))

    node = asyncio.run(store.get_node(stored.key))

    assert (node.kind, node.doc["toolchain"]) == ("solid", TOOLCHAIN)
    assert leaf_key(node.recipe, PARAMS, TYPES, TOOLCHAIN) == stored.key
    assert node.params == {"values": PARAMS, "types": TYPES}
    blob = _solid_row(node)
    assert (blob.kind, blob.bytes, blob.lod) == ("brep", 4, "")
    assert (solids.root / blob.path).read_bytes() == b"brep"
    (solid,) = [f for f in stored.files if f.name == "solid.brep"]
    assert blob.sha256 == hashlib.sha256(b"brep").hexdigest() == solid.sha256


def test_each_mesh_is_recorded_under_its_level_deflections_and_mesher(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"brep"}))

    node = asyncio.run(store.get_node(KEY))

    meshes = sorted((b.lod, b.path.rsplit("/", 1)[1]) for b in node.blobs if b.kind == "glb")
    assert meshes == [
        ("lod=0;linear=0.1;angular=0.1;mesher=stand-in", "model.glb"),
        ("lod=1;linear=0.8;angular=0.5;mesher=stand-in", "lod1.glb"),
        ("lod=2;linear=2.0;angular=1.0;mesher=stand-in", "lod2.glb"),
    ]


#: BOX as two people might write it, with notes of their own beside what it builds.
_NOTED = (
    '"""Who asked for this bar, and why."""\n# a private note\n'
    'params = {"w": 10.0, "n": 2}  # the width\nresult = Box(params["w"], 1, 1)\n',
    '# another private note\nparams = {"w": 10.0, "n": 2}\n'
    'result = Box(params["w"], 1, 1)  # a bar\n',
)


def test_scripts_that_differ_only_in_notes_share_a_node_that_records_none_of_them(
    store, solids, tmp_path
):
    keys = {
        _store_solid(store, solids, _source(tmp_path / str(i), {"solid.brep": b"b"}), code).key
        for i, code in enumerate(_NOTED)
    }

    assert keys == {KEY}
    recorded = asyncio.run(store.get_node(KEY)).recipe
    assert "#" not in recorded
    assert "note" not in recorded
    assert "Who asked" not in recorded
    assert leaf_key(recorded, PARAMS, TYPES, TOOLCHAIN) == KEY


def test_a_recipe_whose_docstring_keys_its_next_string_records_a_text_of_its_key(
    store, solids, tmp_path
):
    # Without the first string, the second would be the body's docstring, and
    # the key leaves a docstring out.
    two = (
        'params = {"w": 10.0, "n": 2}\n\ndef f(x):\n    """doc"""\n    "a second string"\n'
        '    return x  # unchanged\n\nresult = Box(f(params["w"]), 1, 1)\n'
    )
    stored = _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}), two)

    recorded = asyncio.run(store.get_node(stored.key)).recipe

    assert leaf_key(recorded, PARAMS, TYPES, toolchain_identity(helpers_called(two))) == stored.key
    assert "#" not in recorded


def test_a_body_that_was_only_a_docstring_records_none_of_it(store, solids, tmp_path):
    code = (
        'params = {"w": 10.0, "n": 2}\n\ndef unused():\n    """A note of mine alone."""\n\n'
        'result = Box(params["w"], 1, 1)\n'
    )
    stored = _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}), code)

    recorded = asyncio.run(store.get_node(stored.key)).recipe

    assert "note of mine" not in recorded
    assert leaf_key(recorded, PARAMS, TYPES, toolchain_identity(helpers_called(code))) == stored.key


def test_a_recipe_no_text_of_which_keys_to_its_key_is_refused(store, solids, tmp_path, monkeypatch):
    other = "e" * 64
    monkeypatch.setattr(solids, "key_of", lambda recipe, params, types, **_: (other, TOOLCHAIN))

    with pytest.raises(SolidRefused):
        _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    assert solids.entry(other) is None
    assert asyncio.run(store.get_node(other)) is None


def test_files_whose_rows_were_never_written_are_recorded_by_the_next_put(store, solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first"}))
    assert asyncio.run(store.get_node(KEY)) is None

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    blob = _solid_row(asyncio.run(store.get_node(KEY)))
    assert (solids.root / blob.path).read_bytes() == b"first"


def test_rows_left_by_a_retirement_cut_short_follow_the_files_stored_again(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"a", "model.glb": b"g"}))
    solids.retire(KEY)  # files gone, rows left

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"bb"}))

    blob = _solid_row(asyncio.run(store.get_node(KEY)))
    assert (blob.kind, blob.bytes) == ("brep", 2)


def _cut_short(entry):
    (entry / "solid.brep").write_bytes(b"fi")


def _damaged_then_stored_again(store, solids, tmp_path, damage=_cut_short):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    damage(solids.entry(KEY))
    return _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))


@pytest.mark.parametrize(
    "damage",
    [
        _cut_short,
        _DAMAGE["record gone"],
        lambda e: _recorded(e, lambda m: m.pop("measured")),
        _DAMAGE["a coarser mesh changed in place"],
        lambda e: _recorded(e, lambda m: m.pop("meshes")),
    ],
    ids=[
        "solid cut short",
        "record gone",
        "record of no facts",
        "a coarser mesh changed",
        "record of meshes that are not its files",
    ],
)
def test_a_damaged_entry_is_replaced_by_the_next_store_of_its_leaf(store, solids, tmp_path, damage):
    _damaged_then_stored_again(store, solids, tmp_path, damage)

    blob = _solid_row(asyncio.run(store.get_node(KEY)))
    assert (solids.root / blob.path).read_bytes() == b"second"
    assert (blob.bytes, blob.sha256) == (6, hashlib.sha256(b"second").hexdigest())
    assert list((solids.root / ".retired").iterdir()) == []


def test_a_damaged_entry_replaced_is_logged(store, solids, tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        _damaged_then_stored_again(store, solids, tmp_path)

    assert f"the entry stored under {KEY} is damaged" in caplog.text


def test_a_record_that_fails_to_be_read_fails_the_store_and_keeps_the_entry(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    opened = os.open

    def failing_on_the_record(path, *args, **kwargs):
        if Path(path).name == "meta.json":
            raise OSError(errno.EIO, "Input/output error")
        return opened(path, *args, **kwargs)

    monkeypatch.setattr(solid_store.os, "open", failing_on_the_record)
    measure, measured = solids.measure, []

    def recorded(solid, into):
        measured.append(solid)
        return measure(solid, into)

    solids.measure = recorded

    with pytest.raises(OSError, match="Input/output error"):
        _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"first build"
    # Failed on finding the entry, before this build's copy was measured.
    assert measured == []


def test_an_entry_another_put_placed_while_the_damaged_one_was_set_aside_stands(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    take_away = solids._take_away

    def then_another_put(key, **at):
        gone = take_away(key, **at)
        _put(solids, _source(tmp_path / "c", {"solid.brep": b"placed meanwhile"}))
        return gone

    monkeypatch.setattr(solids, "_take_away", then_another_put)

    stored = _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    blob = _solid_row(asyncio.run(store.get_node(KEY)))
    assert (solids.root / blob.path).read_bytes() == b"placed meanwhile"
    assert blob.sha256 == hashlib.sha256(b"placed meanwhile").hexdigest()
    assert not stored.created


def test_an_entry_another_put_placed_after_the_damage_was_found_is_not_set_aside(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    place, met = solids._place, []

    def then_retired_and_put_again(prefix, prepared):
        try:
            return place(prefix, prepared)
        except solid_store.EntryDamaged:
            if not met:  # a direct retirement and put, which take no lock
                met.append(prepared.key)
                solids.retire(prepared.key)
                _put(solids, _source(tmp_path / "c", {"solid.brep": b"placed meanwhile"}))
            raise

    monkeypatch.setattr(solids, "_place", then_retired_and_put_again)

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert met == [KEY]
    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"placed meanwhile"


def test_an_entry_found_sound_and_retired_before_the_put_is_done_is_not_replaced_unmeasured(
    solids, tmp_path, monkeypatch
):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    place, retired = solids._place, []

    def retired_first(prefix, prepared):
        retired.append(solids.retire(prepared.key))
        return place(prefix, prepared)

    monkeypatch.setattr(solids, "_place", retired_first)

    with pytest.raises(SolidRefused, match="retired while this put was made ready") as refused:
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert not isinstance(refused.value, solid_store.EntryDamaged)
    assert retired == [True]
    assert solids.entry(KEY) is None
    assert _left_incoming(solids) == []


def test_a_copy_that_lost_its_place_to_an_entry_retired_since_is_put_in_place(
    store, solids, tmp_path, monkeypatch
):
    placed, lost = solid_store._placed, []

    def lost_once(incoming, claim, key, prefix):
        # As if another put had placed an entry first, retired by the time it is
        # looked for: nothing stands, yet this put made a copy to put there.
        if not lost:
            lost.append(key)
            return False
        return placed(incoming, claim, key, prefix)

    monkeypatch.setattr(solid_store, "_placed", lost_once)

    stored = _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"built"}))

    assert lost
    assert stored.created
    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"built"


def test_other_writers_are_not_kept_waiting_while_a_replacement_copies(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    copy, written = solid_store.staging.copy_file, []

    def another_write_meanwhile(held, name, dest, cap):
        try:
            asyncio.run(store.create_project("someone else's"))
            written.append(True)
        except sqlite3.OperationalError:
            written.append(False)
        return copy(held, name, dest, cap)

    monkeypatch.setattr(solid_store.staging, "copy_file", another_write_meanwhile)

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert written and all(written)


def test_a_damaged_entry_is_replaced_by_a_copy_measured_as_a_first_put_is(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    replacing, handed = Measured(5.0, (1.0, 2.0, 3.0), False), []

    def measure(solid):
        standing = (solids.entry(KEY) / "solid.brep").read_bytes()
        handed.append((solid, standing))
        return replacing

    solids.measure = _meshing(measure)

    stored = _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert handed == [(b"second", b"fi")]
    assert stored.created and stored.measured == replacing
    meta = json.loads((solids.entry(KEY) / "meta.json").read_text(encoding="utf-8"))
    assert meta["measured"] == replacing.written()
    assert [mesh.file for mesh in stored.meshes] == list(LEVELS)
    assert _held(solids)["lod1.glb"] == b"second##"
    rows = asyncio.run(store.get_node(KEY)).blobs
    assert sorted(b.lod for b in rows if b.kind == "glb") == sorted(
        mesh.named() for mesh in stored.meshes
    )


def test_other_writers_are_not_kept_waiting_while_a_replacement_is_measured(
    store, solids, tmp_path
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    written = []

    def another_write_meanwhile(_solid):
        try:
            asyncio.run(store.create_project("someone else's"))
            written.append(True)
        except sqlite3.OperationalError:
            written.append(False)
        return _FACTS

    solids.measure = _meshing(another_write_meanwhile)

    assert _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"})).created
    assert written == [True]


def test_a_put_made_ready_where_a_sound_entry_stood_never_replaces_it(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    place, measured = solids._place, []
    monkeypatch.setattr(solids, "measure", _meshing(lambda solid: measured.append(solid) or _FACTS))

    def damaged_meanwhile(prefix, prepared):
        _cut_short(solids.entry(KEY))  # sound when the put was made ready, so not copied
        return place(prefix, prepared)

    monkeypatch.setattr(solids, "_place", damaged_meanwhile)

    with pytest.raises(solid_store.EntryDamaged):
        _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert measured == []
    assert _held(solids)["solid.brep"] == b"fi"
    assert _left_incoming(solids) == []


def test_a_retired_solid_loses_its_files_rows_and_holders(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    asyncio.run(store.hold_node(KEY, "catalog:bracket"))

    assert asyncio.run(retire_solid(store, solids, KEY))

    assert solids.entry(KEY) is None
    assert list((solids.root / ".retired").iterdir()) == []
    assert asyncio.run(store.get_node(KEY)) is None
    assert asyncio.run(store.node_holders(KEY)) == []


@pytest.mark.parametrize("there", [True, False], ids=["a same-named entry", "nothing"])
def test_a_retirement_takes_nothing_from_where_its_prefix_was_swapped_to_lead(
    store, solids, tmp_path, monkeypatch, there
):
    """Taken through the prefix it holds: a writer of the data directory who swaps
    that prefix for a link meanwhile would otherwise have it retire the same-named
    entry where the link leads, or find nothing there and leave its own."""
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    prefix, moved, elsewhere = solids.root / KEY[:2], tmp_path / "moved", tmp_path / "elsewhere"
    elsewhere.mkdir()
    if there:
        (elsewhere / KEY).mkdir()
        (elsewhere / KEY / "kept").write_bytes(b"not the store's")
        os.utime(elsewhere / KEY, (1_000_000, 1_000_000))
    forget = store.forget_node

    async def swapped_first(key, **kwargs):
        prefix.rename(moved)
        prefix.symlink_to(elsewhere, target_is_directory=True)
        return await forget(key, **kwargs)

    monkeypatch.setattr(store, "forget_node", swapped_first)

    assert asyncio.run(retire_solid(store, solids, KEY))

    assert not (moved / KEY).exists()
    if there:
        assert (elsewhere / KEY / "kept").read_bytes() == b"not the store's"
        assert (elsewhere / KEY).stat().st_mtime == 1_000_000


@pytest.mark.parametrize(
    "when", ["_place", "_swap"], ids=["before it is placed", "before the swap"]
)
def test_a_damaged_entry_s_replacement_takes_nothing_from_where_its_prefix_was_swapped_to_lead(
    store, solids, tmp_path, monkeypatch, when
):
    """Found and set aside through the prefix it holds: a writer of the data directory
    who swaps that prefix for a link meanwhile would otherwise have the replacement
    set aside, and remove, the same-named entry where the link leads in place of the
    damaged one."""
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    prefix, elsewhere = solids.root / KEY[:2], tmp_path / "elsewhere"
    (elsewhere / KEY).mkdir(parents=True)
    (elsewhere / KEY / "kept").write_bytes(b"not the store's")
    os.utime(elsewhere / KEY, (1_000_000, 1_000_000))
    real = getattr(solids, when)

    def swapped_first(*args, **at):
        if not prefix.is_symlink():
            prefix.rename(tmp_path / "moved")
            prefix.symlink_to(elsewhere, target_is_directory=True)
        return real(*args, **at)

    monkeypatch.setattr(solids, when, swapped_first)

    with contextlib.suppress(SolidRefused):
        _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert (elsewhere / KEY / "kept").read_bytes() == b"not the store's"
    assert (elsewhere / KEY).stat().st_mtime == 1_000_000


def test_a_retirement_without_the_lock_refuses_a_prefix_swapped_for_a_link(solids, tmp_path):
    """Found through its prefix opened without following a link: one a writer of the
    data directory swapped for a link is refused, not retired through."""
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    prefix, elsewhere = solids.root / KEY[:2], tmp_path / "elsewhere"
    (elsewhere / KEY).mkdir(parents=True)
    (elsewhere / KEY / "kept").write_bytes(b"not the store's")
    prefix.rename(tmp_path / "moved")
    prefix.symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(OSError) as refused:
        solids.retire(KEY)

    assert refused.value.errno in (errno.ENOTDIR, errno.ELOOP)
    assert (elsewhere / KEY / "kept").read_bytes() == b"not the store's"


def _sound_entry_elsewhere(tmp_path, solid):
    """A sound entry under :data:`KEY` holding ``solid``, as another store wrote it."""
    other = SolidStore(
        tmp_path / "other" / "solids",
        staging_root=tmp_path / "other" / "worker-staging",
        cap=_CAP,
        measure=_measure,
    )
    _put(other, _source(tmp_path / "other-source", {"solid.brep": solid}))
    return other.entry(KEY)


@pytest.mark.parametrize("there", ["nothing", "a sound entry"])
@pytest.mark.parametrize("through", ["store_solid", "put"])
def test_a_put_places_its_copy_in_the_prefix_it_holds_not_where_a_link_leads(
    store, solids, tmp_path, monkeypatch, there, through
):
    """Renamed into the prefix it holds: a writer of the data directory who swaps that
    prefix for a link meanwhile would otherwise have the copy land where the link
    leads."""
    prefix, moved, elsewhere = solids.root / KEY[:2], tmp_path / "moved", tmp_path / "elsewhere"
    prefix.mkdir(parents=True)
    elsewhere.mkdir()
    if there == "a sound entry":
        shutil.copytree(_sound_entry_elsewhere(tmp_path, b"planted"), elsewhere / KEY)
    planted = sorted(p.name for p in elsewhere.rglob("*"))
    real = solids._place

    def swapped_first(*args, **at):
        if not prefix.is_symlink():
            prefix.rename(moved)
            prefix.symlink_to(elsewhere, target_is_directory=True)
        return real(*args, **at)

    monkeypatch.setattr(solids, "_place", swapped_first)
    source = _source(tmp_path / "s", {"solid.brep": b"built"})

    if through == "put":
        stored = _put(solids, source)
    else:
        stored = _store_solid(store, solids, source)

    assert stored.created
    assert (moved / KEY / "solid.brep").read_bytes() == b"built"
    assert sorted(p.name for p in elsewhere.rglob("*")) == planted


@pytest.mark.parametrize("through", ["store_solid", "put"])
def test_a_put_that_finds_its_key_taken_reads_the_entry_in_the_prefix_it_holds(
    store, solids, tmp_path, monkeypatch, through
):
    """Read back through the prefix it holds: an entry planted where a swapped prefix
    leads would otherwise be taken for the one stored under the key, and recorded."""
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first"}))
    prefix, elsewhere = solids.root / KEY[:2], tmp_path / "elsewhere"
    elsewhere.mkdir()
    shutil.copytree(_sound_entry_elsewhere(tmp_path, b"planted"), elsewhere / KEY)
    real = solids._place

    def swapped_first(*args, **at):
        if not prefix.is_symlink():
            prefix.rename(tmp_path / "moved")
            prefix.symlink_to(elsewhere, target_is_directory=True)
        return real(*args, **at)

    monkeypatch.setattr(solids, "_place", swapped_first)
    source = _source(tmp_path / "b", {"solid.brep": b"second"})

    if through == "put":
        stored = _put(solids, source)
    else:
        stored = _store_solid(store, solids, source)

    assert not stored.created
    (solid,) = [f for f in stored.files if f.name == "solid.brep"]
    assert solid.sha256 == hashlib.sha256(b"first").hexdigest()


@pytest.mark.parametrize("planted", ["a link to a sound entry", "a file"])
def test_an_entry_swapped_for_a_link_or_a_file_is_read_as_damage(
    solids, tmp_path, monkeypatch, planted
):
    """What stands under the key is read as an entry only as a directory, opened
    without following a link: a link to a sound entry elsewhere would otherwise
    answer as the one stored."""
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first"}))
    entry, real = solids.entry(KEY), solids._place

    def swapped_first(prefix, prepared):
        entry.rename(tmp_path / "moved")
        if planted == "a file":
            entry.write_bytes(b"not an entry")
        else:
            entry.symlink_to(_sound_entry_elsewhere(tmp_path, b"planted"), target_is_directory=True)
        return real(prefix, prepared)

    monkeypatch.setattr(solids, "_place", swapped_first)

    with pytest.raises(solid_store.EntryDamaged):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"second"}))


def test_a_put_refuses_an_incoming_holder_that_is_a_link(solids, tmp_path):
    """Its copy is made in ``.incoming`` opened without following a link: one a writer
    of the data directory swapped for a link would have the copy written, and
    measured, where it leads."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    solids.root.mkdir(parents=True)
    (solids.root / ".incoming").symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(OSError) as refused:
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))

    assert refused.value.errno in (errno.ENOTDIR, errno.ELOOP)
    assert list(elsewhere.iterdir()) == []
    assert solids.entry(KEY) is None


@pytest.mark.parametrize("then", ["left", "swapped back before the record is written"])
def test_a_put_places_nothing_from_where_its_incoming_holder_was_swapped_to_lead(
    solids, tmp_path, monkeypatch, then
):
    """The meshes are written into, and taken from, the directory made for them in
    the copy claimed, held open: with ``.incoming`` swapped for a link while the
    solid is measured, a copy planted where the link leads is neither taken nor
    touched. Left swapped, the copy is not put in place; swapped back, it is, as
    this put's own solid and meshes."""
    holder, moved, elsewhere = solids.root / ".incoming", tmp_path / "moved", tmp_path / "elsewhere"
    measure, write_meta, planted = solids.measure, solid_store._write_meta, []

    def swapped_first(solid, into):
        (claimed,) = os.listdir(holder)
        copy = elsewhere / claimed
        holder.rename(moved)
        holder.symlink_to(elsewhere, target_is_directory=True)
        (copy / ".meshes").mkdir(parents=True)
        (copy / "solid.brep").write_bytes(b"planted")
        for name in LEVELS:
            (copy / ".meshes" / name).write_bytes(b"planted")
        planted.append(copy)
        return measure(solid, into)

    def swapped_back(*args, **kwargs):
        holder.unlink()
        moved.rename(holder)
        return write_meta(*args, **kwargs)

    solids.measure = swapped_first
    if then == "swapped back before the record is written":
        monkeypatch.setattr(solid_store, "_write_meta", swapped_back)
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))
        held = _held(solids)
        assert held["solid.brep"] == b"built"
        assert all(held[name].startswith(b"built") for name in LEVELS)
    else:
        with pytest.raises(OSError):
            _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))
        assert solids.entry(KEY) is None

    (copy,) = planted
    assert (copy / "solid.brep").read_bytes() == b"planted"
    assert {p.name: p.read_bytes() for p in (copy / ".meshes").iterdir()} == dict.fromkeys(
        LEVELS, b"planted"
    )


def _measured_by_a_worker(monkeypatch, tmp_path, before=None):
    """A store measuring on a stand-in worker reached as a real one is, and the solids sent.

    The worker writes every level's mesh into the directory it is sent, as
    a real one does, each a byte shorter than the one before; ``before`` is
    called with the request's body first. The worker client takes them out of
    staging into the directory the store hands it, as it does for a real one.
    """
    import urllib.request

    sent = []

    def worker(req, timeout=None):
        body = json.loads(req.data.decode())
        sent.append(base64.b64decode(body["solids"][0]))
        if before is not None:
            before(body)
        run = Path(body["export_dir"])
        for level, file in enumerate(LEVELS):
            (run / file).write_bytes(b"m" * (len(LEVELS) - level))
        said = {
            "ok": True,
            "volume": 6.0,
            "bbox": [1.0, 2.0, 3.0],
            "manifold": True,
            "levels": _LEVELS_SAID,
            "glb_path": str(run / LEVELS[0]),
        }
        return io.BytesIO(json.dumps(said).encode())

    monkeypatch.setattr(urllib.request, "urlopen", worker)
    data = tmp_path / "data"
    config = Settings(worker_url="http://worker:9000", worker_staging_dir=tmp_path / "staging")
    solids = SolidStore(
        data / "solids", staging_root=tmp_path / "staging", cap=_CAP, measure=on_the_worker(config)
    )
    return solids, sent


@pytest.mark.parametrize("swapped", [".incoming", ".meshes"])
def test_a_measurement_writes_and_removes_nothing_where_a_swapped_directory_leads(
    monkeypatch, tmp_path, swapped
):
    """The worker's meshes are taken into the directory the store made for them and
    holds open: by path, ``.incoming``, or the meshes' own directory, swapped for a
    link during the measurement had the files an earlier build would leave there
    removed, and the worker's written, wherever the link leads."""
    elsewhere = tmp_path / "elsewhere"

    def swap(_body):
        holder = solids.root / ".incoming"
        (claimed,) = os.listdir(holder)
        if swapped == ".incoming":
            victim = elsewhere / claimed / ".meshes"
            moved, link, target = holder, holder, elsewhere
        else:
            victim = elsewhere / ".meshes"
            moved, link, target = holder / claimed / ".meshes", holder / claimed / ".meshes", victim
        victim.mkdir(parents=True)
        (victim / LEVELS[0]).write_bytes(b"not the store's")
        moved.rename(moved.with_name("moved"))
        link.symlink_to(target, target_is_directory=True)

    solids, _ = _measured_by_a_worker(monkeypatch, tmp_path, before=swap)
    taken_from, meshes_taken = [], solids._meshes_taken

    def recorded(made, claim, meshes):
        taken_from.append(sorted(os.listdir(made)))
        return meshes_taken(made, claim, meshes)

    monkeypatch.setattr(solids, "_meshes_taken", recorded)

    if swapped == ".incoming":
        # Left a link, ``.incoming`` is not renamed out of: the copy is not put in place.
        with pytest.raises(OSError):
            _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))
    else:
        # The directory moved away from its name would be put in place with the copy.
        with pytest.raises(SolidRefused, match="moved while the solid was measured"):
            _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))
        assert solids.entry(KEY) is None

    assert taken_from == [sorted(LEVELS)]
    (led,) = list(elsewhere.rglob(LEVELS[0]))
    assert {p.name: p.read_bytes() for p in led.parent.iterdir()} == {LEVELS[0]: b"not the store's"}


def test_what_is_measured_is_the_solid_a_put_copied_whatever_its_holder_leads_to(
    monkeypatch, tmp_path
):
    """The solid is read through the copy the put claimed: by path, ``.incoming``
    swapped for a link once the copy was taken had another solid measured and
    meshed, and its facts and meshes put in place with this one."""
    elsewhere = tmp_path / "elsewhere"
    holder = None

    def swapped_back(_body):
        holder.unlink()
        (tmp_path / "moved").rename(holder)

    solids, sent = _measured_by_a_worker(monkeypatch, tmp_path, before=swapped_back)
    holder, take = solids.root / ".incoming", solids._take

    def swapped_once_taken(source, claim):
        taken = take(source, claim)
        (claimed,) = os.listdir(holder)
        (elsewhere / claimed).mkdir(parents=True)
        (elsewhere / claimed / "solid.brep").write_bytes(b"another")
        holder.rename(tmp_path / "moved")
        holder.symlink_to(elsewhere, target_is_directory=True)
        return taken

    monkeypatch.setattr(solids, "_take", swapped_once_taken)

    _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))

    assert sent == [b"built"]


def test_a_link_planted_in_a_put_s_copy_is_not_written_through(solids, tmp_path):
    """Its record is made, not opened, in the directory it claimed: by path, a link
    planted under the record's name would have the record written over whatever
    the link leads to."""
    victim = tmp_path / "victim"
    victim.write_bytes(b"kept")
    measure = solids.measure

    def planted_first(solid, into):
        (claimed,) = os.listdir(solids.root / ".incoming")
        (solids.root / ".incoming" / claimed / "meta.json").symlink_to(victim)
        return measure(solid, into)

    solids.measure = planted_first

    with pytest.raises(SolidRefused, match="record"):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))

    assert victim.read_bytes() == b"kept"
    assert solids.entry(KEY) is None


def test_a_put_writes_its_copy_only_into_the_directory_it_claimed(solids, tmp_path, monkeypatch):
    """The solid is copied, and the meshes' directory made, through the directory
    claimed: by path, ``.incoming`` swapped for a link once claimed would have them
    written where the link leads."""
    holder, elsewhere = solids.root / ".incoming", tmp_path / "elsewhere"
    take, led = solids._take, []

    def swapped_first(source, claim):
        (claimed,) = os.listdir(holder)
        holder.rename(tmp_path / "moved")
        holder.symlink_to(elsewhere, target_is_directory=True)
        (elsewhere / claimed).mkdir(parents=True)
        led.append(elsewhere / claimed)
        return take(source, claim)

    monkeypatch.setattr(solids, "_take", swapped_first)

    with pytest.raises((SolidRefused, OSError)):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))

    (copy,) = led
    assert list(copy.iterdir()) == []
    assert solids.entry(KEY) is None


def test_the_store_s_mark_is_not_linked_to_what_a_link_in_its_place_leads_to(
    solids, tmp_path, monkeypatch
):
    """Linked into place without following a link: followed, a link swapped in for the
    file written would make the mark another name for what it leads to."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.write_text(_ID)
    link = os.link

    def swapped_first(source, target, **at):
        os.unlink(source, dir_fd=at.get("src_dir_fd"))
        os.symlink(elsewhere, source, dir_fd=at.get("src_dir_fd"))
        return link(source, target, **at)

    monkeypatch.setattr(solid_store.os, "link", swapped_first)

    solids.recorded_by(_ID)

    mark = solids.root / "recorded-by"
    assert not os.path.samestat(os.stat(mark, follow_symlinks=False), os.stat(elsewhere))


def test_a_put_places_only_the_copy_it_claimed(solids, tmp_path, monkeypatch):
    """Renamed out of ``.incoming`` only where the name there, asked just before, is
    still the directory the put claimed: a writer of the data directory who put
    another in its place would otherwise have that one put in place under the key."""
    real = solids._place

    def replaced_first(prefix, prepared):
        prepared.incoming.rename(tmp_path / "aside")
        prepared.incoming.mkdir()
        (prepared.incoming / "solid.brep").write_bytes(b"planted")
        return real(prefix, prepared)

    monkeypatch.setattr(solids, "_place", replaced_first)

    with pytest.raises(SolidRefused, match="moved before it was put in place"):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"built"}))

    assert solids.entry(KEY) is None


@pytest.mark.parametrize("through", ["retire", "retire_solid"])
def test_a_retirement_refuses_a_retired_holder_that_is_a_link(store, solids, tmp_path, through):
    """Set aside into ``.retired`` opened without following a link: one a writer of the
    data directory swapped for a link would have the entry moved where it leads."""
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"built"}))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (solids.root / ".retired").symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(OSError) as refused:
        if through == "retire":
            solids.retire(KEY)
        else:
            asyncio.run(retire_solid(store, solids, KEY))

    assert refused.value.errno in (errno.ENOTDIR, errno.ELOOP)
    assert list(elsewhere.iterdir()) == []
    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"built"


def test_the_store_s_mark_refuses_an_incoming_holder_that_is_a_link(solids, tmp_path):
    """Written in ``.incoming`` opened without following a link, as a put's copy is."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    solids.root.mkdir(parents=True)
    (solids.root / ".incoming").symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(OSError) as refused:
        solids.recorded_by(_ID)

    assert refused.value.errno in (errno.ENOTDIR, errno.ELOOP)
    assert list(elsewhere.iterdir()) == []
    assert not (solids.root / "recorded-by").exists()


def test_a_retirement_that_cannot_remove_the_files_keeps_the_rows(
    store, solids, tmp_path, monkeypatch
):
    # Files before the rows commit: rows left naming gone files serve nothing,
    # where files left without rows would be recorded again by the next put.
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    def refused(key, **at):
        raise OSError("read-only file system")

    monkeypatch.setattr(solids, "_take_away", refused)

    with pytest.raises(OSError):
        asyncio.run(retire_solid(store, solids, KEY))

    assert asyncio.run(store.get_node(KEY)) is not None


def test_the_rows_of_a_solid_are_removed_only_once_its_files_are_taken_away(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    seen = []
    take_away = solids._take_away

    def watched(key, **at):
        seen.append(sqlite3.connect(store.db_path).execute("SELECT count(*) FROM nodes").fetchone())
        return take_away(key, **at)

    monkeypatch.setattr(solids, "_take_away", watched)

    asyncio.run(retire_solid(store, solids, KEY))

    assert seen == [(1,)]
    assert asyncio.run(store.get_node(KEY)) is None


def test_the_key_names_the_toolchain_the_store_is_given_not_this_engine_s(
    solids, tmp_path, monkeypatch
):
    other = ";".join(["build123d=build123d==0.0.1", *TOOLCHAIN.split(";")[1:]])
    monkeypatch.setattr(solids, "toolchain", lambda helpers: other)

    stored = _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    assert stored.key == leaf_key(BOX, PARAMS, TYPES, other) != KEY


#: A toolchain in the form one is written in, that the store here keys nothing with.
_ELSEWHERE_BUILT = ";".join(["build123d=build123d==0.0.1", *TOOLCHAIN.split(";")[1:]])


@pytest.mark.parametrize("built_on", [_ELSEWHERE_BUILT, None], ids=["another", "none named"])
def test_a_solid_built_on_another_toolchain_than_its_key_names_is_refused(
    store, solids, tmp_path, built_on
):
    source = _source(tmp_path / "s", {"solid.brep": b"b"})

    with pytest.raises(SolidRefused, match="nothing was stored"):
        asyncio.run(
            store_solid(
                store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=built_on
            )
        )

    assert solids.entry(KEY) is None
    assert asyncio.run(store.get_node(KEY)) is None


def test_a_build_that_named_no_toolchain_is_refused_before_the_worker_is_asked(
    store, solids, tmp_path, monkeypatch
):
    def asked(helpers):
        raise AssertionError("the worker was asked a toolchain no answer could match")

    monkeypatch.setattr(solids, "toolchain", asked)
    source = _source(tmp_path / "s", {"solid.brep": b"b"})

    with pytest.raises(SolidRefused, match="named no toolchain"):
        asyncio.run(
            store_solid(
                store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=None
            )
        )


@pytest.mark.parametrize("built_on", [_ELSEWHERE_BUILT, None], ids=["another", "none named"])
def test_a_bare_put_of_a_solid_built_on_another_toolchain_is_refused(solids, tmp_path, built_on):
    source = _source(tmp_path / "s", {"solid.brep": b"b"})

    with pytest.raises(SolidRefused, match="nothing was stored"):
        _put(solids, source, built_on=built_on)

    assert solids.entry(KEY) is None


def test_a_bare_put_of_a_build_that_named_no_toolchain_asks_the_worker_nothing(
    solids, tmp_path, monkeypatch
):
    def asked(helpers):
        raise AssertionError("the worker was asked a toolchain no answer could match")

    source = _source(tmp_path / "s", {"solid.brep": b"b"})
    monkeypatch.setattr(solids, "toolchain", asked)

    with pytest.raises(SolidRefused, match="named no toolchain"):
        solids.put(source, recipe=BOX, params=PARAMS, types=TYPES, built_on=None)


@pytest.mark.parametrize("write", ["put", "store", "retire", "retire files", "sweep"])
def test_a_root_that_has_come_to_reach_staging_is_refused_at_every_write(store, tmp_path, write):
    data = tmp_path / "data"
    solids = SolidStore(data / "solids", staging_root=data / "staging", cap=_CAP, measure=_measure)
    (data / "staging").mkdir(parents=True)
    (data / "solids").symlink_to(data / "staging")
    source = _source(tmp_path / "s", {"solid.brep": b"b"})
    writes = {
        "put": lambda: _put(solids, source),
        "store": lambda: _store_solid(store, solids, source),
        "retire": lambda: asyncio.run(retire_solid(store, solids, KEY)),
        "retire files": lambda: solids.retire(KEY),
        "sweep": lambda: solids.sweep(grace=0),
    }

    with pytest.raises(SolidRefused, match="overlaps"):
        writes[write]()

    assert list((data / "staging").iterdir()) == []


def test_a_root_that_comes_to_reach_staging_as_a_put_begins_copies_nothing_there(
    tmp_path, monkeypatch
):
    data = tmp_path / "data"
    (data / "staging").mkdir(parents=True)
    solids = SolidStore(data / "solids", staging_root=data / "staging", cap=_CAP, measure=_measure)
    solids.root.mkdir(parents=True)
    source = _source(tmp_path / "s", {"solid.brep": b"b"})
    mkdir, copy, copied_into = os.mkdir, solid_store.staging.copy_file, []

    def swapped_as_it_is_made(path, *args, dir_fd=None, **kwargs):
        # The claimed directory is made in ``.incoming`` held open.
        if dir_fd is not None and not (data / "solids").is_symlink():
            (data / "solids").rename(data / "aside")
            (data / "solids").symlink_to(data / "staging")
        return mkdir(path, *args, dir_fd=dir_fd, **kwargs)

    def recorded(held, name, dest, cap):
        copied_into.append(Path(dest).resolve())
        return copy(held, name, dest, cap)

    monkeypatch.setattr(solid_store.os, "mkdir", swapped_as_it_is_made)
    monkeypatch.setattr(solid_store.staging, "copy_file", recorded)

    with pytest.raises(SolidRefused, match="overlaps"):
        _put(solids, source)

    staging_root = (data / "staging").resolve()
    assert not any(staging_root in dest.parents for dest in copied_into)
    assert list((data / "staging").rglob("*")) == []


async def _take_the_lock(solids):
    async with solid_store._locked(solids, KEY):
        pass


def _open_on(path):
    """This process's descriptors open on ``path``."""
    found = []
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            if os.readlink(f"/proc/self/fd/{fd}") == str(path):
                found.append(fd)
    return found


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/fd is Linux's")
def test_a_waiter_cancelled_while_its_prefix_is_made_leaves_nothing_open(solids, monkeypatch):
    """The prefix is opened on the loop once a thread has made it: opened in that
    thread, a waiter cancelled meanwhile would leave it open, with no one to close it."""
    made, release, prefix_of = threading.Event(), threading.Event(), solids._prefix

    def slowly(key):
        made.set()
        release.wait(10)
        return prefix_of(key)

    monkeypatch.setattr(solids, "_prefix", slowly)

    async def cancelled():
        waiter = asyncio.ensure_future(_take_the_lock(solids))
        await asyncio.to_thread(made.wait, 10)
        waiter.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await waiter
        release.set()

    asyncio.run(cancelled())  # ends once the thread making the prefix has

    assert _open_on(solids.root / KEY[:2]) == []


def _lock_is_free(solids):
    held = os.open(solids._dir(KEY).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(held)
    return True


def _slowed(solids, monkeypatch, name):
    started, ended = threading.Event(), threading.Event()
    call = getattr(solids, name)

    def slow(*args, **kwargs):
        started.set()
        ended.wait(5)
        return call(*args, **kwargs)

    monkeypatch.setattr(solids, name, slow)
    return started, ended


@pytest.mark.parametrize("slow", ["files", "rows"])
@pytest.mark.parametrize("cancels", [1, 2])
def test_a_cancelled_store_keeps_the_key_s_lock_until_its_files_and_rows_are_written(
    store, solids, tmp_path, monkeypatch, cancels, slow
):
    if slow == "files":
        writing, written = _slowed(solids, monkeypatch, "_place")
    else:
        writing, written = threading.Event(), threading.Event()
        record = store.record_solid_node

        async def slow_record(*args, **kwargs):
            writing.set()
            await asyncio.to_thread(written.wait, 5)
            return await record(*args, **kwargs)

        monkeypatch.setattr(store, "record_solid_node", slow_record)
    source = _source(tmp_path / "s", {"solid.brep": b"b"})

    async def go():
        storing = asyncio.create_task(
            store_solid(
                store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
            )
        )
        await asyncio.to_thread(writing.wait, 5)
        for _ in range(cancels):
            storing.cancel()
            await asyncio.sleep(0.05)
        other = asyncio.create_task(_take_the_lock(solids))
        await asyncio.sleep(0.2)
        held_while_writing = not other.done()
        written.set()
        with pytest.raises(asyncio.CancelledError):
            await storing
        await other
        return held_while_writing

    assert asyncio.run(go())
    assert asyncio.run(store.get_node(KEY)) is not None


def test_a_cancelled_retirement_keeps_the_key_s_lock_until_its_files_are_taken_away(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    taking, taken = _slowed(solids, monkeypatch, "_take_away")

    async def go():
        retiring = asyncio.create_task(retire_solid(store, solids, KEY))
        await asyncio.to_thread(taking.wait, 5)
        retiring.cancel()
        await asyncio.sleep(0.1)
        other = asyncio.create_task(_take_the_lock(solids))
        await asyncio.sleep(0.2)
        held_while_taking = not other.done()
        taken.set()
        with pytest.raises(asyncio.CancelledError):
            await retiring
        await other
        return held_while_taking

    assert asyncio.run(go())
    assert solids.entry(KEY) is None
    assert asyncio.run(store.get_node(KEY)) is None


@pytest.mark.parametrize("write", ["store", "retire"])
def test_the_key_s_lock_outlasts_a_task_cancelled_outright_while_its_thread_writes(
    store, solids, tmp_path, monkeypatch, write
):
    source = _source(tmp_path / "s", {"solid.brep": b"b"})
    if write == "retire":
        _store_solid(store, solids, source)
    writing, written = _slowed(solids, monkeypatch, "_take_away" if write == "retire" else "_place")

    def work():
        if write == "retire":
            return retire_solid(store, solids, KEY)
        return store_solid(
            store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
        )

    async def go():
        writer = asyncio.create_task(work())
        await asyncio.to_thread(writing.wait, 5)
        for task in asyncio.all_tasks():  # as a loop shutting down does
            if task is not asyncio.current_task():
                task.cancel()
        # Ended, or waiting for its thread: either way the lock is asked of now.
        await asyncio.wait({writer}, timeout=0.2)
        free_while_writing = _lock_is_free(solids)
        written.set()
        with pytest.raises(asyncio.CancelledError):
            await writer
        return free_while_writing

    assert not asyncio.run(go())
    assert _lock_is_free(solids)
    if write == "store":
        # The copy was the thread's to place, and nothing took it from under it.
        assert _held(solids)["solid.brep"] == b"b"


@pytest.mark.parametrize("replacing", [False, True], ids=["first", "replacing a damaged entry"])
def test_a_store_measures_with_no_key_s_lock_held(store, solids, tmp_path, monkeypatch, replacing):
    if replacing:
        _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
        _cut_short(solids.entry(KEY))
    free = []

    def measuring(solid):
        solids._prefix(KEY)  # the lock's directory, so whether it is held can be asked
        free.append(_lock_is_free(solids))
        return _FACTS

    monkeypatch.setattr(solids, "measure", _meshing(measuring))

    assert _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"})).created
    assert free == [True]


def test_stores_of_different_keys_measure_one_at_a_time(store, solids, tmp_path, monkeypatch):
    guard, at_once, seen = threading.Lock(), [0], []

    def measuring(solid):
        with guard:
            at_once[0] += 1
            seen.append(at_once[0])
        time.sleep(0.2)
        with guard:
            at_once[0] -= 1
        return _FACTS

    monkeypatch.setattr(solids, "measure", _meshing(measuring))

    async def go():
        return await asyncio.gather(
            *(
                store_solid(
                    store,
                    solids,
                    _source(tmp_path / f"s{n}", {"solid.brep": f"b{n}".encode()}),
                    recipe=BOX,
                    params={"w": float(n), "n": 2},
                    types=TYPES,
                    built_on=TOOLCHAIN,
                )
                for n in range(3)
            )
        )

    stored = asyncio.run(go())

    assert len({s.key for s in stored}) == 3 and all(s.created for s in stored)
    assert seen == [1, 1, 1]


def test_a_put_kept_waiting_past_the_gate_s_wait_is_refused(store, solids, tmp_path, monkeypatch):
    monkeypatch.setattr(solid_store, "_GATE_WAIT_SECS", 0.2)
    measuring = threading.Event()
    measured = []

    def slow(solid):
        measured.append(solid)
        measuring.set()
        time.sleep(1.0)
        return _FACTS

    monkeypatch.setattr(solids, "measure", _meshing(slow))

    def put(n):
        source = _source(tmp_path / f"s{n}", {"solid.brep": f"b{n}".encode()})
        params = {"w": float(n), "n": 2}
        return store_solid(
            store, solids, source, recipe=BOX, params=params, types=TYPES, built_on=TOOLCHAIN
        )

    async def go():
        first = asyncio.create_task(put(1))
        await asyncio.to_thread(measuring.wait, 5)
        with pytest.raises(SolidRefused, match="busy"):
            await put(2)
        return await first

    assert asyncio.run(go()).created
    assert len(measured) == 1


#: Longer than any wait in the gate test takes when the gate works, and short
#: enough that a gate that does not fails the test instead of hanging it.
_LONGEST_WAIT_SECS = 60.0


def test_a_put_refused_at_the_gate_leaves_it_passing_one_at_a_time(
    store, solids, tmp_path, monkeypatch
):
    monkeypatch.setattr(solid_store, "_GATE_WAIT_SECS", 0.2)
    measuring, release = threading.Event(), threading.Event()
    guard, at_once, seen = threading.Lock(), [0], []

    def slow(solid):
        with guard:
            at_once[0] += 1
            seen.append(at_once[0])
        measuring.set()
        if not release.is_set():
            # Held until the second put has given way: a minute on the slowest
            # machine, and a gate that let the second put past fails rather than
            # hangs, held here with nothing to release it.
            release.wait(_LONGEST_WAIT_SECS)
        else:
            # Long enough for a put let past the gate beside it to be counted.
            time.sleep(0.6)
        with guard:
            at_once[0] -= 1
        return _FACTS

    monkeypatch.setattr(solids, "measure", _meshing(slow))

    def put(n):
        source = _source(tmp_path / f"s{n}", {"solid.brep": f"b{n}".encode()})
        params = {"w": float(n), "n": 2}
        return store_solid(
            store, solids, source, recipe=BOX, params=params, types=TYPES, built_on=TOOLCHAIN
        )

    async def go():
        first = asyncio.create_task(put(1))
        await asyncio.to_thread(measuring.wait, 5)
        with pytest.raises(SolidRefused, match="busy"):
            await put(2)
        release.set()
        await first
        # Waiting a minute, far past how long the gate is held on any machine,
        # so neither gives way; a permit the refused put kept fails them both
        # in that minute rather than hanging.
        monkeypatch.setattr(solid_store, "_GATE_WAIT_SECS", _LONGEST_WAIT_SECS)
        await asyncio.gather(put(3), put(4))

    asyncio.run(go())

    assert seen == [1, 1, 1]


def test_the_gate_of_a_closed_loop_is_let_go(store, solids, tmp_path):
    def contended(tag):
        async def go():
            await asyncio.gather(
                *(
                    store_solid(
                        store,
                        solids,
                        _source(tmp_path / f"{tag}{n}", {"solid.brep": f"{tag}{n}".encode()}),
                        recipe=BOX,
                        params={"w": float(n), "n": 2},
                        types=TYPES,
                        built_on=TOOLCHAIN,
                    )
                    for n in range(2)
                )
            )

        asyncio.run(go())

    contended("a")
    contended("b")

    assert len(solid_store._GATES) == 1


def test_a_copy_given_up_before_it_was_placed_is_removed(store, solids, tmp_path, monkeypatch):
    held = os.open(solids._prefix(KEY), os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(held, fcntl.LOCK_EX)
    waiting = threading.Event()
    prefix = solids._prefix

    def asked(key):
        waiting.set()  # the copy is made and measured, and the put waits on the lock
        return prefix(key)

    monkeypatch.setattr(solids, "_prefix", asked)
    source = _source(tmp_path / "s", {"solid.brep": b"b"})

    async def go():
        writer = asyncio.create_task(
            store_solid(
                store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
            )
        )
        await asyncio.to_thread(waiting.wait, 5)
        await asyncio.sleep(0.05)
        for task in asyncio.all_tasks():  # as a loop shutting down does
            if task is not asyncio.current_task():
                task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writer

    try:
        asyncio.run(go())
    finally:
        os.close(held)

    assert _left_incoming(solids) == []
    assert solids.entry(KEY) is None


def test_a_hold_given_up_before_its_thread_starts_lets_the_lock_go_and_runs_nothing(solids):
    lock = os.open(solids._prefix(KEY), os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX)
    hold = solid_store._Hold(lock)
    os.close(lock)
    assert not _lock_is_free(solids)
    called = []

    hold.give_up()

    assert _lock_is_free(solids)
    with pytest.raises(SolidRefused, match="given up"):
        hold.run(called.append, "ran")
    assert called == []


def test_a_hold_keeps_the_lock_for_as_long_as_its_thread_runs(solids):
    lock = os.open(solids._prefix(KEY), os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX)
    hold = solid_store._Hold(lock)
    os.close(lock)

    assert hold.run(_lock_is_free, solids) is False
    hold.give_up()  # the thread's to let go, and it has
    assert _lock_is_free(solids)


def test_a_thread_starting_as_its_hold_is_given_up_never_writes_without_the_lock(solids):
    lock = os.open(solids._prefix(KEY), os.O_RDONLY | os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX)
    hold = solid_store._Hold(lock)
    os.close(lock)
    running, release, free_while_running = threading.Event(), threading.Event(), []

    def work():
        running.set()
        release.wait(5)
        free_while_running.append(_lock_is_free(solids))

    def start():
        with contextlib.suppress(SolidRefused):
            hold.run(work)

    thread = threading.Thread(target=start)

    class Interleaved:
        """The hold's mutex, starting the thread the first time ``give_up`` lets go of it."""

        def __init__(self):
            self.inner, self.first = threading.Lock(), True

        def __enter__(self):
            self.inner.acquire()

        def __exit__(self, *exc):
            self.inner.release()
            if self.first and threading.current_thread() is threading.main_thread():
                self.first = False
                thread.start()
                running.wait(0.5)

    hold._mutex = Interleaved()

    hold.give_up()
    release.set()
    thread.join(5)

    assert True not in free_while_running
    assert _lock_is_free(solids)


def test_a_store_that_fails_after_its_caller_has_gone_says_so(
    store, solids, tmp_path, monkeypatch, caplog
):
    writing, written = threading.Event(), threading.Event()

    def failing(*args, **kwargs):
        writing.set()
        written.wait(5)
        raise OSError(errno.EIO, "the disk failed")

    monkeypatch.setattr(solids, "_place", failing)
    source = _source(tmp_path / "s", {"solid.brep": b"b"})

    async def go():
        storing = asyncio.create_task(
            store_solid(
                store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
            )
        )
        await asyncio.to_thread(writing.wait, 5)
        storing.cancel()
        await asyncio.sleep(0.05)
        written.set()
        with pytest.raises(asyncio.CancelledError):
            await storing

    with caplog.at_level(logging.WARNING, logger=solid_store.__name__):
        asyncio.run(go())

    said = [r for r in caplog.records if "after its caller had gone" in r.getMessage()]
    assert said and "the disk failed" in str(said[0].exc_info[1])


@pytest.mark.parametrize("removed_links", [0, 2], ids=["as Linux counts", "as macOS counts"])
def test_a_directory_swept_before_it_is_claimed_is_given_up_for_a_new_one(
    solids, tmp_path, monkeypatch, removed_links
):
    flock, fstat, swept = fcntl.flock, os.fstat, []

    def swept_first(held, operation):
        if not swept:
            (made,) = (solids.root / ".incoming").iterdir()
            made.rmdir()
            swept.append(made)
        return flock(held, operation)

    def counted(held):
        found = fstat(held)
        if not (stat.S_ISDIR(found.st_mode) and found.st_nlink == 0):
            return found
        # A removed directory still open: no links on Linux, its two on macOS.
        fields = list(found)
        fields[stat.ST_NLINK] = removed_links
        return os.stat_result(fields)

    monkeypatch.setattr(solid_store.fcntl, "flock", swept_first)
    monkeypatch.setattr(solid_store.os, "fstat", counted)

    stored = _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    assert swept and stored.created
    assert _left_incoming(solids) == []


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/fd is Linux's")
def test_a_claim_that_cannot_be_locked_leaves_no_descriptor_open(solids, tmp_path, monkeypatch):
    def no_locks(held, operation):
        raise OSError(errno.ENOLCK, "no locks here")

    source = _source(tmp_path / "s", {"solid.brep": b"b"})
    monkeypatch.setattr(solid_store.fcntl, "flock", no_locks)
    open_before = len(os.listdir("/proc/self/fd"))

    with pytest.raises(OSError, match="no locks here"):
        _put(solids, source)

    assert len(os.listdir("/proc/self/fd")) == open_before


def test_an_entry_being_retired_is_not_swept_from_under_it(solids, tmp_path, monkeypatch):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    hour_ago = time.time() - 3600
    os.utime(solids.entry(KEY), (hour_ago, hour_ago))
    rename, swept = os.rename, []

    def rename_then_sweep(source, destination, **at):
        rename(source, destination, **at)
        if Path(destination).parent.name == ".retired":
            swept.extend(solids.sweep(grace=600))

    monkeypatch.setattr(os, "rename", rename_then_sweep)

    prefix = os.open(solids.root / KEY[:2], os.O_RDONLY | os.O_DIRECTORY)
    try:
        gone = solids._take_away(KEY, prefix=prefix)
    finally:
        os.close(prefix)

    assert swept == []
    assert gone is not None and gone.is_dir()


def _flushes(monkeypatch):
    events = []
    fsync, rename = os.fsync, os.rename

    def synced(fd):
        events.append(("sync", os.readlink(f"/proc/self/fd/{fd}")))
        fsync(fd)

    def renamed(source, target, **at):
        rename(source, target, **at)
        held = at.get("src_dir_fd")
        where = "" if held is None else os.readlink(f"/proc/self/fd/{held}") + "/"
        events.append(("rename", f"{where}{source}"))

    monkeypatch.setattr(solid_store.os, "fsync", synced)
    monkeypatch.setattr(solid_store.os, "rename", renamed)
    return events


def _around_the_rename_into_place(events):
    """The entry renamed into place, and what was flushed before and after it."""
    (into_place,) = [
        i for i, (what, path) in enumerate(events) if what == "rename" and ".incoming" in path
    ]

    def flushed(span):
        return {path for what, path in span if what == "sync"}

    return events[into_place][1], flushed(events[:into_place]), flushed(events[into_place + 1 :])


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/fd is Linux's")
def test_an_entry_is_flushed_before_it_is_renamed_into_place(solids, tmp_path, monkeypatch):
    events = _flushes(monkeypatch)

    _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    incoming, before, after = _around_the_rename_into_place(events)
    names = ("solid.brep", *LEVELS, "meta.json")
    assert {incoming, *(f"{incoming}/{n}" for n in names)} <= before
    # The entry's new prefix directory is itself an entry of the root.
    assert str(solids.root) in before
    assert str(solids.entry(KEY).parent) in after


@pytest.mark.skipif(sys.platform != "linux", reason="/proc/self/fd is Linux's")
def test_an_entry_replacing_a_damaged_one_is_flushed_around_its_rename(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    events = _flushes(monkeypatch)

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    incoming, before, after = _around_the_rename_into_place(events)
    assert {incoming, f"{incoming}/solid.brep", f"{incoming}/meta.json"} <= before
    assert str(solids.entry(KEY).parent) in after


def test_the_first_row_and_its_holders_outlast_a_second_store(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    asyncio.run(store.hold_node(KEY, "version:1"))
    first = asyncio.run(store.get_node(KEY)).created_at

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"b"}))

    assert asyncio.run(store.get_node(KEY)).created_at == first
    assert asyncio.run(store.node_holders(KEY)) == ["version:1"]


def test_something_else_at_an_entry_s_place_fails_the_put_until_it_is_retired(solids, tmp_path):
    (solids.root / KEY[:2]).mkdir(parents=True)
    (solids.root / KEY[:2] / KEY).write_bytes(b"not an entry")

    with pytest.raises(NotADirectoryError):
        _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))

    assert solids.retire(KEY)
    assert list((solids.root / ".retired").iterdir()) == []
    assert _put(solids, _source(tmp_path / "b", {"solid.brep": b"b"})).created


def test_a_retirement_another_got_to_first_says_there_was_none(solids, tmp_path, monkeypatch):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    rename = os.rename

    def beaten(source, target, **at):
        solid_store._discard(solids.entry(KEY))  # the other retirement
        rename(source, target, **at)

    monkeypatch.setattr(solid_store.os, "rename", beaten)

    assert not solids.retire(KEY)


def test_what_a_cut_short_put_or_retirement_left_is_swept_once_old(solids, tmp_path):
    for holder, name in ((".incoming", "old"), (".incoming", "new"), (".retired", "old")):
        _source(solids.root / holder / name, {"solid.brep": b"b"})
    hour_ago = time.time() - 3600
    for holder in (".incoming", ".retired"):
        os.utime(solids.root / holder / "old", (hour_ago, hour_ago))

    swept = solids.sweep(grace=600)

    assert sorted(p.relative_to(solids.root).as_posix() for p in swept) == [
        ".incoming/old",
        ".retired/old",
    ]
    assert [p.name for p in (solids.root / ".incoming").iterdir()] == ["new"]


def test_a_put_still_writing_is_not_swept_however_old_its_directory_looks(solids):
    incoming, claim = solids._claim_incoming()
    try:
        hour_ago = time.time() - 3600
        os.utime(incoming, (hour_ago, hour_ago))

        assert solids.sweep(grace=600) == []
    finally:
        os.close(claim)

    assert solids.sweep(grace=600) == [incoming]


def test_what_goes_between_listing_and_looking_is_passed_over(solids, monkeypatch):
    (solids.root / ".incoming").mkdir(parents=True)
    listdir = os.listdir

    def listed_with_one_gone(holder):
        found = listdir(holder)
        return [*found, "gone"] if isinstance(holder, int) else found

    monkeypatch.setattr(solid_store.os, "listdir", listed_with_one_gone)

    assert solids.sweep(grace=0) == []


def test_a_stray_file_set_aside_is_swept(solids):
    (solids.root / ".retired").mkdir(parents=True)
    (solids.root / ".retired" / "stray").write_bytes(b"not an entry")

    assert [p.name for p in solids.sweep(grace=0)] == ["stray"]
    assert list((solids.root / ".retired").iterdir()) == []


def test_a_sweep_removes_nothing_from_where_a_holder_swapped_for_a_link_leads(
    solids, tmp_path, caplog
):
    """A holder a writer of the data directory swapped for a link is not swept: it
    would otherwise have everything old enough where the link leads removed."""
    holder = ".retired"
    (solids.root / holder).mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    _source(elsewhere / "kept", {"solid.brep": b"not the store's"})
    hour_ago = time.time() - 3600
    os.utime(elsewhere / "kept", (hour_ago, hour_ago))
    (solids.root / holder).rename(tmp_path / "moved")
    (solids.root / holder).symlink_to(elsewhere, target_is_directory=True)

    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        swept = solids.sweep(grace=600)

    assert swept == []
    assert (elsewhere / "kept" / "solid.brep").read_bytes() == b"not the store's"
    assert "is not a directory of the store's, so it is not swept" in caplog.text


def test_a_sweep_removes_what_it_listed_from_the_holder_it_opened(solids, tmp_path, monkeypatch):
    """Not by its path: a holder swapped for a link once listed would otherwise have
    the sweep remove the same-named entry where the link leads."""
    holder, moved, elsewhere = solids.root / ".incoming", tmp_path / "moved", tmp_path / "elsewhere"
    _source(holder / "old", {"solid.brep": b"b"})
    _source(elsewhere / "old", {"solid.brep": b"not the store's"})
    hour_ago = time.time() - 3600
    for old in (holder / "old", elsewhere / "old"):
        os.utime(old, (hour_ago, hour_ago))
    listdir = os.listdir

    def listed_then_swapped(held):
        found = listdir(held)
        if isinstance(held, int) and not holder.is_symlink():
            holder.rename(moved)
            holder.symlink_to(elsewhere, target_is_directory=True)
        return found

    monkeypatch.setattr(solid_store.os, "listdir", listed_then_swapped)

    solids.sweep(grace=600)

    assert not (moved / "old").exists()
    assert (elsewhere / "old" / "solid.brep").read_bytes() == b"not the store's"


def test_what_set_aside_cannot_be_removed_is_logged_rather_than_raised(tmp_path, caplog):
    """Removed after the call it serves has its answer, which a raise here would replace."""
    (tmp_path / "a file").write_bytes(b"")

    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        solid_store._discard(tmp_path / "a file" / "under it")

    assert "could not remove" in caplog.text


def test_an_entry_set_aside_counts_its_age_from_its_retirement(solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    hour_ago = time.time() - 3600
    os.utime(solids.entry(KEY), (hour_ago, hour_ago))

    prefix = os.open(solids.root / KEY[:2], os.O_RDONLY | os.O_DIRECTORY)
    try:
        gone = solids._take_away(KEY, prefix=prefix)
    finally:
        os.close(prefix)

    assert gone.lstat().st_mtime > hour_ago + 3000
    assert solids.sweep(grace=600) == []


def test_a_key_s_lock_is_waited_for(solids):
    order = []

    async def second():
        async with solid_store._locked(solids, KEY):
            order.append("second")

    async def go():
        async with solid_store._locked(solids, KEY):
            waiting = asyncio.create_task(second())
            await asyncio.sleep(0.1)
            order.append("first done")
        await waiting

    asyncio.run(go())

    assert order == ["first done", "second"]


@pytest.mark.parametrize("call", ["store", "retire"])
def test_storing_and_retiring_wait_for_the_key_s_lock(store, solids, tmp_path, call):
    source = _source(tmp_path / "s", {"solid.brep": b"b"})
    if call == "retire":
        _store_solid(store, solids, source)

    async def go():
        async with solid_store._locked(solids, KEY):
            if call == "store":
                task = asyncio.create_task(
                    store_solid(
                        store,
                        solids,
                        source,
                        recipe=BOX,
                        params=PARAMS,
                        types=TYPES,
                        built_on=TOOLCHAIN,
                    )
                )
            else:
                task = asyncio.create_task(retire_solid(store, solids, KEY))
            await asyncio.sleep(0.2)
            during = await store.get_node(KEY)
        await task
        return during, await store.get_node(KEY)

    during, after = asyncio.run(go())

    assert (during is None) == (call == "store")
    assert (after is None) == (call == "retire")


async def _member_of(store, parent, child):
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "INSERT INTO nodes (key, kind, doc_json, created_at) VALUES (?, 'members', '{}', ?)",
            (parent, "1999-01-01T00:00:00+00:00"),
        )
        await db.execute(
            "INSERT INTO node_members (parent_key, name, child_key, placement_json)"
            " VALUES (?, 'leg', ?, '[]')",
            (parent, child),
        )
        await db.commit()


def test_no_item_is_keyed_by_a_solid_between_the_check_and_its_retirement(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    refuse, added = cadless.store._refuse_a_member, []

    async def then_an_item_stored(db, key):
        await refuse(db, key)
        added.append(_an_item_keyed_by_it_is_stored_now(store.db_path))

    monkeypatch.setattr(cadless.store, "_refuse_a_member", then_an_item_stored)

    asyncio.run(retire_solid(store, solids, KEY))

    assert added == [False]


def test_a_solid_an_item_is_keyed_by_is_not_retired(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    asyncio.run(_member_of(store, "c" * 64, KEY))

    with pytest.raises(SolidRefused, match="retire that first"):
        asyncio.run(retire_solid(store, solids, KEY))

    assert solids.entry(KEY) is not None
    assert asyncio.run(store.get_node(KEY)) is not None


def _damaged_and_keyed_by_an_item(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    asyncio.run(_member_of(store, "c" * 64, KEY))
    _cut_short(solids.entry(KEY))


def test_a_damaged_entry_an_item_is_keyed_by_is_refused_not_replaced(store, solids, tmp_path):
    _damaged_and_keyed_by_an_item(store, solids, tmp_path)

    with pytest.raises(SolidRefused, match="retire that first"):
        _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"fi"
    assert _left_incoming(solids) == []


def test_a_copy_let_go_is_removed_off_the_event_loop(store, solids, tmp_path, monkeypatch):
    _damaged_and_keyed_by_an_item(store, solids, tmp_path)
    discard, on_the_loop = solid_store._discard, []

    def discarded(path, **at):
        on_the_loop.append(threading.current_thread() is threading.main_thread())
        discard(path, **at)

    monkeypatch.setattr(solid_store, "_discard", discarded)

    with pytest.raises(SolidRefused, match="retire that first"):
        _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    # The meshes' own directory is removed too, in the thread that measured.
    assert on_the_loop == [False, False]
    assert _left_incoming(solids) == []


class _OneWorker(concurrent.futures.ThreadPoolExecutor):
    """A loop's executor with one worker, as a busy one is.

    Told to, it holds the next job back behind one that waits for :attr:`gate`,
    and sets :attr:`held_back` once that job waits in the queue. The wait is
    bounded, so a store that awaits a job queued behind it fails a test rather
    than hanging it.
    """

    def __init__(self):
        super().__init__(max_workers=1)
        self.gate = threading.Event()
        self.held_back = asyncio.Event()
        self._hold_next = False

    def hold_the_next_job_back(self):
        self._hold_next = True

    def submit(self, fn, /, *args, **kwargs):
        if self._hold_next:
            self._hold_next = False
            super().submit(self.gate.wait, 5)
            self.held_back.set()
        return super().submit(fn, *args, **kwargs)


def _then_hold_back(solids, monkeypatch, name, pool):
    call = getattr(solids, name)

    def held_back_after(*args, **kwargs):
        try:
            return call(*args, **kwargs)
        finally:
            pool.hold_the_next_job_back()

    monkeypatch.setattr(solids, name, held_back_after)


def test_a_retirement_cancelled_at_every_turn_still_removes_what_it_set_aside(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))

    async def go():
        pool = _OneWorker()
        asyncio.get_running_loop().set_default_executor(pool)
        # The next job after the files are set aside is their removal.
        _then_hold_back(solids, monkeypatch, "_take_away", pool)
        retiring = asyncio.create_task(retire_solid(store, solids, KEY))
        try:
            await asyncio.wait_for(pool.held_back.wait(), 5)
            while not retiring.done():  # cancelled again at every turn of the loop
                retiring.cancel()
                await asyncio.sleep(0)
        finally:
            pool.gate.set()

    asyncio.run(go())

    assert solids.entry(KEY) is None
    assert list((solids.root / ".retired").iterdir()) == []


def _stored_with_every_task_cancelled(
    store, solids, monkeypatch, source, *, held_back_after, while_it_waits=lambda: None
):
    """Store ``source``, cancelling every task while the job after ``held_back_after`` waits.

    The job waits in a one-worker executor's queue, and every task is cancelled,
    as a loop shutting down does. Returns what ``while_it_waits`` returns, called
    once the store has ended and before that job is let run.
    """

    async def go():
        pool = _OneWorker()
        asyncio.get_running_loop().set_default_executor(pool)
        _then_hold_back(solids, monkeypatch, held_back_after, pool)
        writer = asyncio.create_task(
            store_solid(
                store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
            )
        )
        try:
            await asyncio.wait_for(pool.held_back.wait(), 5)
            for task in asyncio.all_tasks():
                if task is not asyncio.current_task():
                    task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await writer
            return while_it_waits()
        finally:
            pool.gate.set()

    return asyncio.run(go())


def test_a_copy_whose_removal_is_still_waiting_is_already_let_go(
    store, solids, tmp_path, monkeypatch
):
    _damaged_and_keyed_by_an_item(store, solids, tmp_path)

    # The job after the copy is refused is its removal. Where the process ends
    # with it still waiting, the sweep finds the copy claimed by no one.
    swept = _stored_with_every_task_cancelled(
        store,
        solids,
        monkeypatch,
        _source(tmp_path / "b", {"solid.brep": b"second"}),
        held_back_after="_place",
        while_it_waits=lambda: solids.sweep(grace=0),
    )

    assert [left.parent.name for left in swept] == [".incoming"]
    assert _left_incoming(solids) == []


def test_a_refused_copy_is_removed_though_every_task_is_cancelled_while_its_removal_waits(
    store, solids, tmp_path, monkeypatch
):
    _damaged_and_keyed_by_an_item(store, solids, tmp_path)

    # The job after the copy is refused is its removal.
    _stored_with_every_task_cancelled(
        store,
        solids,
        monkeypatch,
        _source(tmp_path / "b", {"solid.brep": b"second"}),
        held_back_after="_place",
    )

    assert _left_incoming(solids) == []


def test_a_replaced_entry_is_removed_though_every_task_is_cancelled_while_its_removal_waits(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))

    # The job after the swap is the removal of the entry it set aside.
    _stored_with_every_task_cancelled(
        store,
        solids,
        monkeypatch,
        _source(tmp_path / "b", {"solid.brep": b"second"}),
        held_back_after="_swap",
    )

    assert (solids.entry(KEY) / "solid.brep").read_bytes() == b"second"
    assert list((solids.root / ".retired").iterdir()) == []


def test_a_damaged_entry_an_item_is_keyed_by_is_logged(store, solids, tmp_path, caplog):
    _damaged_and_keyed_by_an_item(store, solids, tmp_path)

    with (
        caplog.at_level(logging.WARNING, logger="cadless.solid_store"),
        contextlib.suppress(SolidRefused),
    ):
        _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    said = [r.getMessage() for r in caplog.records if "retire that first" in r.getMessage()]
    assert said and f"the entry stored under {KEY} is damaged" in said[0]


def _an_item_keyed_by_it_is_stored_now(db_path):
    """Whether another connection adds an item keyed by the solid, without waiting."""
    other = sqlite3.connect(db_path, timeout=0.05)
    try:
        other.execute(
            "INSERT INTO node_members (parent_key, name, child_key, placement_json)"
            " VALUES (?, 'leg', ?, '[]')",
            ("c" * 64, KEY),
        )
        other.commit()
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        other.close()


def test_no_item_is_keyed_by_a_solid_while_it_is_replaced(store, solids, tmp_path, monkeypatch):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    take_away, added = solids._take_away, []

    def an_item_stored_as_it_is_set_aside(key, **at):
        added.append(_an_item_keyed_by_it_is_stored_now(store.db_path))
        return take_away(key, **at)

    monkeypatch.setattr(solids, "_take_away", an_item_stored_as_it_is_set_aside)

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert added == [False]


def test_no_item_is_keyed_by_a_solid_while_its_rows_are_replaced(
    store, solids, tmp_path, monkeypatch
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    _cut_short(solids.entry(KEY))
    write, added = cadless.store._write_solid_rows, []

    async def an_item_stored_as_the_rows_are_written(db, key, **rows):
        added.append(_an_item_keyed_by_it_is_stored_now(store.db_path))
        await write(db, key, **rows)

    monkeypatch.setattr(cadless.store, "_write_solid_rows", an_item_stored_as_the_rows_are_written)

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert added == [False]


@pytest.mark.parametrize("write", ["replace", "retire"])
def test_no_item_is_keyed_by_a_solid_while_a_write_cancelled_outright_still_acts_on_it(
    store, solids, tmp_path, monkeypatch, write
):
    _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    if write == "replace":
        _cut_short(solids.entry(KEY))
    taking, taken = _slowed(solids, monkeypatch, "_take_away")

    def work():
        if write == "retire":
            return retire_solid(store, solids, KEY)
        second = _source(tmp_path / "b", {"solid.brep": b"second"})
        return store_solid(
            store, solids, second, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
        )

    async def go():
        writer = asyncio.create_task(work())
        await asyncio.to_thread(taking.wait, 5)
        for _ in range(2):  # as a loop shutting down does, and then again
            for task in asyncio.all_tasks():
                if task is not asyncio.current_task():
                    task.cancel()
            await asyncio.sleep(0.05)
        await asyncio.wait({writer}, timeout=0.2)
        added = _an_item_keyed_by_it_is_stored_now(store.db_path)
        taken.set()
        with contextlib.suppress(asyncio.CancelledError):
            await writer
        return added

    assert asyncio.run(go()) is False
    # What the cancelled write set aside is removed all the same.
    assert list((solids.root / ".retired").iterdir()) == []


def test_a_node_is_held_and_let_go_by_its_owners(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    asyncio.run(store.hold_node(KEY, "version:2"))
    asyncio.run(store.hold_node(KEY, "catalog:bracket"))
    asyncio.run(store.hold_node(KEY, "version:2"))
    assert asyncio.run(store.node_holders(KEY)) == ["catalog:bracket", "version:2"]

    asyncio.run(store.release_node(KEY, "version:2"))
    assert asyncio.run(store.node_holders(KEY)) == ["catalog:bracket"]


def test_a_key_with_no_node_cannot_be_held(store):
    with pytest.raises(LookupError):
        asyncio.run(store.hold_node(KEY, "version:2"))


def test_a_node_is_not_held_by_no_one(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    with pytest.raises(ValueError, match="owner is empty"):
        asyncio.run(store.hold_node(KEY, ""))


def test_a_database_made_before_the_solid_store_gains_it_in_place(tmp_path):
    db = tmp_path / "db.sqlite"
    legacy = sqlite3.connect(db)
    legacy.executescript(
        "CREATE TABLE projects (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,"
        " created_at TEXT NOT NULL, updated_at TEXT NOT NULL, current_version_id INTEGER);"
        "CREATE TABLE script_versions (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " project_id INTEGER NOT NULL, prompt TEXT NOT NULL, code TEXT, ok INTEGER NOT NULL,"
        " error TEXT, volume REAL, bbox_json TEXT, created_at TEXT NOT NULL);"
        "INSERT INTO projects(name,created_at,updated_at) VALUES ('old','t','t');"
        "INSERT INTO script_versions(project_id,prompt,ok,created_at) VALUES (1,'legacy',1,'t');"
    )
    legacy.commit()
    legacy.close()

    asyncio.run(Store(db_path=db, artifacts_dir=tmp_path / "a").init())

    migrated = sqlite3.connect(db)
    tables = {r[0] for r in migrated.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    columns = {r[1] for r in migrated.execute("PRAGMA table_info(script_versions)")}
    (root_key,) = migrated.execute("SELECT root_key FROM script_versions").fetchone()
    migrated.close()
    assert {"nodes", "node_members", "blobs", "node_owners"} <= tables
    assert "root_key" in columns and root_key is None


def test_the_store_measures_its_own_copy_before_putting_it_in_place(solids, tmp_path, monkeypatch):
    source = _source(tmp_path / "s", {"solid.brep": b"the solid"})
    handed, take = [], solids._take

    def taken_then_changed(source, claim):
        taken = take(source, claim)
        (source / "solid.brep").write_bytes(b"the build's, changed since")
        return taken

    monkeypatch.setattr(solids, "_take", taken_then_changed)

    def measure(solid):
        handed.append((solid, solids.entry(KEY)))
        return _FACTS

    solids.measure = _meshing(measure)
    _put(solids, source)

    ((data, entry_then),) = handed
    assert data == b"the solid"
    assert entry_then is None, "measured after the entry was put in place"


def test_a_copy_whose_solid_is_no_longer_a_plain_file_is_refused_unmeasured(
    solids, tmp_path, monkeypatch
):
    """The solid measured is read from the copy as a file the store takes: one that
    became a link since it was copied is refused as a solid that cannot be measured,
    not measured through the link."""
    take, measured = solids._take, []

    def taken_then_linked(source, claim):
        taken = take(source, claim)
        os.unlink("solid.brep", dir_fd=claim)
        os.symlink(tmp_path / "s" / "solid.brep", "solid.brep", dir_fd=claim)
        return taken

    monkeypatch.setattr(solids, "_take", taken_then_linked)
    solids.measure = lambda solid, into: measured.append(solid)

    with pytest.raises(SolidRefused, match="cannot be measured"):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"the solid"}))
    assert measured == []
    assert solids.entry(KEY) is None


def test_a_copy_whose_solid_was_rewritten_in_place_is_refused_unmeasured(
    solids, tmp_path, monkeypatch
):
    """What is measured is the solid as copied: rewritten in place since, through no
    link, it is another solid, refused rather than measured and recorded with this one."""
    take, measured = solids._take, []

    def taken_then_rewritten(source, claim):
        taken = take(source, claim)
        rewritten = os.open("solid.brep", os.O_WRONLY | os.O_TRUNC, dir_fd=claim)
        with open(rewritten, "wb") as out:
            out.write(b"another")
        return taken

    monkeypatch.setattr(solids, "_take", taken_then_rewritten)
    solids.measure = lambda solid, into: measured.append(solid)

    with pytest.raises(SolidRefused, match="changed after it was copied"):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"the solid"}))
    assert measured == []
    assert solids.entry(KEY) is None


def test_a_copy_whose_solid_grew_past_the_solid_cap_is_refused_unread(tmp_path, monkeypatch):
    """The solid is read for measuring within the cap it was copied to, so one grown past
    it since is refused before it is read whole, whatever the store's cap for others."""
    data = tmp_path / "data"
    solids = SolidStore(
        data / "solids", staging_root=data / "staging", cap=_CAP, solid_cap=16, measure=_measure
    )
    take = solids._take

    def taken_then_grown(source, claim):
        taken = take(source, claim)
        grown = os.open("solid.brep", os.O_WRONLY | os.O_APPEND, dir_fd=claim)
        with open(grown, "wb") as out:
            out.write(b"#" * 32)
        return taken

    monkeypatch.setattr(solids, "_take", taken_then_grown)

    with pytest.raises(SolidRefused, match="is 41 bytes, past the cap of 16"):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"the solid"}))
    assert solids.entry(KEY) is None


def test_what_was_measured_is_the_entry_s_record(solids, tmp_path):
    stored = _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    assert stored.measured == _FACTS
    meta = json.loads((solids.entry(KEY) / "meta.json").read_text(encoding="utf-8"))
    assert meta["measured"] == {"volume": 6.0, "bbox": [1.0, 2.0, 3.0], "manifold": True}


@pytest.mark.parametrize(
    "measured",
    [
        SolidRefused("the worker refused it"),
        Measured(0.0, (1.0, 1.0, 1.0), True),
        Measured(float("nan"), (1.0, 1.0, 1.0), True),
        Measured(1.0, (1.0, float("inf"), 1.0), True),
        Measured(10**400, (1.0, 1.0, 1.0), True),
        Measured(1.0, (1.0, -1.0, 1.0), None),
        Measured(7.0, (1.0, 2.0, 3.0), True),
        None,
    ],
    ids=[
        "refused",
        "no-volume",
        "nan-volume",
        "infinite-side",
        "volume-past-any-float",
        "negative-side",
        "more-than-its-box-holds",
        "not-facts",
    ],
)
def test_a_solid_that_does_not_measure_as_one_is_not_stored(solids, tmp_path, measured):
    def measure(_solid):
        if isinstance(measured, Exception):
            raise measured
        return measured

    solids.measure = _meshing(measure)

    with pytest.raises(SolidRefused):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    assert solids.entry(KEY) is None
    assert list((solids.root / ".incoming").iterdir()) == []


def test_a_key_already_stored_is_not_measured_again(solids, tmp_path):
    calls = []

    def measure(solid):
        calls.append(solid)
        return _FACTS

    solids.measure = _meshing(measure)
    first = _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    again = _put(solids, _source(tmp_path / "b", {"solid.brep": b"other"}))

    assert len(calls) == 1
    assert (first.created, again.created) == (True, False)
    assert again.measured == first.measured == _FACTS


@pytest.mark.parametrize(
    "measured",
    [
        None,
        {"volume": 6.0, "bbox": [1, 2], "manifold": True},
        {"volume": 10**400, "bbox": [1, 2, 3], "manifold": True},
        {"volume": 6.0, "bbox": [1, 2, 3], "manifold": "yes"},
    ],
    ids=["none", "a-box-of-two-sides", "a-volume-past-any-float", "a-manifold-of-text"],
)
def test_an_entry_recording_no_facts_of_its_solid_cannot_be_read(solids, tmp_path, measured):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    meta_file = solids.entry(KEY) / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    if measured is None:
        del meta["measured"]
    else:
        meta["measured"] = measured
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(SolidRefused, match="cannot be read"):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"b"}))


def _no_worker(**changes):
    return settings.model_copy(update={"worker_url": ""} | changes)


def test_with_no_worker_nothing_is_stored(tmp_path):
    data = tmp_path / "data"
    solids = SolidStore(
        data / "solids",
        staging_root=data / "staging",
        cap=_CAP,
        measure=on_the_worker(_no_worker()),
    )

    with pytest.raises(SolidRefused, match="no worker measured the solid"):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    assert solids.entry(KEY) is None


@pytest.fixture
def into(tmp_path):
    """A directory held open, as the store hands a measurement the one for its meshes."""
    held = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    yield held
    os.close(held)


def test_a_solid_past_what_a_measurement_may_send_is_refused_unsent(monkeypatch, into):
    sent = []
    monkeypatch.setattr(solid_store, "measure_solids", lambda kit, **_: sent.append(kit))

    with pytest.raises(SolidRefused, match="past the 4"):
        on_the_worker(_no_worker(worker_measure_max_bytes=4))(b"12345", into)
    assert sent == []


def test_a_refusal_repeats_only_the_start_of_what_the_worker_said(monkeypatch, into):
    said = "the worker's own words " * 1000
    monkeypatch.setattr(solid_store, "measure_solids", lambda kit, **_: ExecResult(False, said))

    with pytest.raises(SolidRefused) as refused:
        on_the_worker(_no_worker())(b"b", into)
    assert said[:300] in str(refused.value)
    assert len(str(refused.value)) < 400


def _measured_as(meshes):
    """A measurement whose solid measures and whose meshes are ``meshes(solid, into)``."""
    return lambda solid, into: Measurement(_FACTS, tuple(meshes(solid, into)))


def _refused_unstored(solids, tmp_path, match):
    with pytest.raises(SolidRefused, match=match):
        _put(solids, _source(tmp_path / "s", {"solid.brep": b"brep"}))
    assert solids.entry(KEY) is None
    assert _left_incoming(solids) == []


@pytest.mark.parametrize(
    "made",
    [lambda m: m[:2], lambda m: (), lambda m: (m[0], m[2], m[1]), lambda m: (*m, m[2])],
    ids=["a-level-short", "none", "out-of-order", "a-level-twice"],
)
def test_meshes_that_are_not_every_level_finest_first_store_nothing(solids, tmp_path, made):
    solids.measure = _measured_as(lambda solid, into: made(_meshes(solid, into)))

    _refused_unstored(solids, tmp_path, "not every level")


def _rewritten(level, change):
    """Stand-in meshes with ``level``'s file and record changed by ``change(into, name, mesh)``,
    ``into`` the directory held open that the meshes are written in."""

    def meshes(solid, into):
        made = list(_meshes(solid, into))
        made[level] = change(into, LEVELS[level], made[level])
        return made

    return meshes


def _read_in(held, name):
    with open(os.open(name, os.O_RDONLY, dir_fd=held), "rb") as found:
        return found.read()


def _rewrite_in(held, name, data):
    with open(os.open(name, os.O_WRONLY | os.O_TRUNC, dir_fd=held), "wb") as out:
        out.write(data)


def _grown(into, name, mesh):
    _rewrite_in(into, name, _read_in(into, name) + b"#" * 10)
    return mesh


def _denser(_into, _name, mesh):
    return Mesh(mesh.level, mesh.file, mesh.linear, mesh.angular, 100, mesh.mesher)


@pytest.mark.parametrize("change", [_grown, _denser], ids=["more-bytes", "more-triangles"])
@pytest.mark.parametrize("level", [1, 2])
def test_a_mesh_larger_than_the_one_finer_than_it_stores_nothing(solids, tmp_path, level, change):
    solids.measure = _measured_as(_rewritten(level, change))

    _refused_unstored(solids, tmp_path, "is larger than")


def test_a_mesh_no_smaller_than_the_one_finer_than_it_is_stored(solids, tmp_path):
    # The worker gives a level the finer one's file where cutting it coarser
    # made it no smaller, so equal is a level, not a refusal.
    def same(into, name, mesh):
        _rewrite_in(into, name, _read_in(into, "model.glb"))
        return Mesh(mesh.level, mesh.file, mesh.linear, mesh.angular, 3, mesh.mesher)

    solids.measure = _measured_as(_rewritten(1, same))

    assert _put(solids, _source(tmp_path / "s", {"solid.brep": b"brep"})).created


def _unlinked(into, name, mesh):
    os.unlink(name, dir_fd=into)
    return mesh


def _linked(into, name, mesh):
    data = _read_in(into, name)
    os.unlink(name, dir_fd=into)
    copy = os.open("..", os.O_RDONLY | os.O_DIRECTORY, dir_fd=into)
    try:
        _write_in(copy, "elsewhere", data)  # in the copy, discarded with it
    finally:
        os.close(copy)
    os.symlink("../elsewhere", name, dir_fd=into)
    return mesh


def _swollen(into, name, mesh):
    _rewrite_in(into, name, b"#" * (_CAP + 1))
    return mesh


@pytest.mark.parametrize(
    ("change", "match"),
    [(_unlinked, "removed"), (_linked, "not a plain file"), (_swollen, "past the cap")],
    ids=["named-but-not-written", "a-link", "past-the-cap"],
)
def test_a_mesh_file_that_is_not_one_a_build_writes_stores_nothing(solids, tmp_path, change, match):
    solids.measure = _measured_as(_rewritten(0, change))

    _refused_unstored(solids, tmp_path, match)


@pytest.mark.parametrize(
    "facts",
    [
        {"linear": True},
        {"linear": 0.0},
        {"angular": float("nan")},
        {"angular": "0.5"},
        {"triangles": -1},
        {"triangles": 2.0},
        {"mesher": "a;lod=0"},
        {"mesher": ""},
        {"mesher": "x" * 401},
        {"mesher": "line\nbreak"},
        {"file": "lod2.glb"},
        {"level": 3},
        {"level": True},
        {"extra": 1},
    ],
    ids=lambda facts: "-".join(f"{k}={v!r}"[:24] for k, v in facts.items()),
)
def test_a_mesh_whose_facts_are_not_a_level_s_is_refused(facts):
    written = Mesh(1, "lod1.glb", 0.8, 0.5, 10, "stand-in").written() | facts

    with pytest.raises(ValueError):
        Mesh.read(written)


def test_a_mesh_s_facts_are_read_back_as_written():
    mesh = Mesh(2, "lod2.glb", 2.0, 1.0, 48, "a+b,ocp=7.8")

    assert Mesh.read(json.loads(json.dumps(mesh.written()))) == mesh


def test_an_entry_records_its_meshes_and_a_later_put_answers_with_them(solids, tmp_path):
    first = _put(solids, _source(tmp_path / "a", {"solid.brep": b"brep"}))

    again = _put(solids, _source(tmp_path / "b", {"solid.brep": b"brep"}))

    meta = json.loads((solids.entry(KEY) / "meta.json").read_text(encoding="utf-8"))
    assert [m["file"] for m in meta["meshes"]] == list(LEVELS)
    assert again.meshes == first.meshes and len(first.meshes) == len(LEVELS)


def _as_recorded_before_meshes(solids):
    """The entry under ``KEY`` as one stored before meshes were made with it: its
    solid and the build's own glb, and a record naming no meshes."""
    entry = solids.entry(KEY)
    for name in LEVELS[1:]:
        (entry / name).unlink()
    (entry / "model.glb").write_bytes(b"the build's")
    meta = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
    del meta["meshes"]
    meta["files"] = {
        "solid.brep": meta["files"]["solid.brep"],
        "model.glb": {"bytes": 11, "sha256": hashlib.sha256(b"the build's").hexdigest()},
    }
    (entry / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_an_entry_recorded_before_meshes_were_made_with_it_has_none(store, solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"brep"}))
    _as_recorded_before_meshes(solids)

    again = _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"brep"}))

    assert again.meshes == ()
    assert solids.held(KEY, 100) == (b"brep", _FACTS)
    rows = asyncio.run(store.get_node(KEY)).blobs
    assert sorted((b.kind, b.lod) for b in rows) == [("brep", ""), ("glb", "")]


@pytest.mark.parametrize(
    "damage",
    [
        lambda meta: meta.pop("meshes"),
        lambda meta: meta["files"].pop("lod2.glb"),
    ],
    ids=["a-level-s-file-with-no-mesh", "a-mesh-with-no-file"],
)
def test_an_entry_whose_meshes_are_not_its_files_cannot_be_read(solids, tmp_path, damage):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"brep"}))
    meta_file = solids.entry(KEY) / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    damage(meta)
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(SolidRefused, match="cannot be read"):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"brep"}))


def test_an_entry_recording_meshes_that_are_not_a_level_s_cannot_be_read(solids, tmp_path):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"brep"}))
    meta_file = solids.entry(KEY) / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["meshes"][1]["mesher"] = "a;b"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(SolidRefused, match="cannot be read"):
        _put(solids, _source(tmp_path / "b", {"solid.brep": b"brep"}))


def test_the_meshes_are_written_apart_from_the_copy_measured(solids, tmp_path):
    handed = []

    def measure(solid, into):
        (claimed,) = os.listdir(solids.root / ".incoming")
        copy = solids.root / ".incoming" / claimed
        (name,) = [
            n for n in os.listdir(copy) if os.path.samestat(os.lstat(copy / n), os.fstat(into))
        ]
        handed.append((name, os.listdir(into)))
        return Measurement(_FACTS, _meshes(solid, into))

    solids.measure = measure
    _put(solids, _source(tmp_path / "s", {"solid.brep": b"brep"}))

    ((name, there),) = handed
    assert name not in ("solid.brep", *LEVELS)
    assert there == []
    assert not (solids.entry(KEY) / name).exists()


def _measured_on(monkeypatch, result):
    sent = []

    def measure_solids(kit, **asked):
        sent.append(asked)
        return result

    monkeypatch.setattr(solid_store, "measure_solids", measure_solids)
    return sent


_LEVELS_SAID = [
    Mesh(n, file, linear, angular, 3 - n, "a mesher").written()
    for n, (file, (linear, angular)) in enumerate(zip(LEVELS, _CUTS, strict=True))
]


def test_the_worker_is_asked_to_write_every_level_as_a_glb_where_it_is_told(monkeypatch, into):
    sent = _measured_on(
        monkeypatch,
        ExecResult(True, volume=6.0, bbox=(1.0, 2.0, 3.0), manifold=True, levels=_LEVELS_SAID),
    )

    got = on_the_worker(_no_worker())(b"b", into)

    ((asked),) = [{k: v for k, v in a.items() if k != "config"} for a in sent]
    # Its STEP too, and the box it stands in: what places it without loading it.
    assert asked == {
        "export_dir": into,
        "kinds": ["glb", "step"],
        "check": CheckRequest(order=[0]),
        "levels": True,
    }
    assert got.box is None
    assert got.measured == _FACTS
    assert [mesh.written() for mesh in got.meshes] == _LEVELS_SAID


@pytest.mark.parametrize(
    ("levels", "match"),
    [(None, "made no meshes"), ([{"level": 0}], "not a solid's")],
    ids=["none", "a-level-without-its-facts"],
)
def test_a_worker_s_levels_that_are_missing_or_unread_are_refused(monkeypatch, into, levels, match):
    _measured_on(
        monkeypatch,
        ExecResult(True, volume=6.0, bbox=(1.0, 2.0, 3.0), manifold=True, levels=levels),
    )

    with pytest.raises(SolidRefused, match=match):
        on_the_worker(_no_worker())(b"b", into)


# ---- collecting what no one holds --------------------------------------------

_LONG_AGO = "2000-01-01T00:00:00+00:00"
_GRACE = 3600.0


def _leaf(n):
    """A recipe of its own, so a key of its own."""
    return BOX.replace('Box(params["w"], 1, 1)', f'Box(params["w"], {n}, 1)')


async def _used_at(store, key, when):
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute("UPDATE nodes SET used_at = ? WHERE key = ?", (when, key))
        await db.commit()


def _collect(store, solids, keep_bytes=0):
    return asyncio.run(collect(store, solids, grace=_GRACE, keep_bytes=keep_bytes))


def _unused_for_long(store, solids, tmp_path, count):
    """``count`` solids no one holds, last used long ago: the oldest-used first."""
    keys = [
        _store_solid(store, solids, _source(tmp_path / str(n), {"solid.brep": b"b"}), _leaf(n)).key
        for n in range(1, count + 1)
    ]
    # Used in the reverse of key order, so an order by key is not mistaken for one by use.
    keys.sort(reverse=True)
    for day, key in enumerate(keys, start=1):
        asyncio.run(_used_at(store, key, f"2000-01-{day:02d}T00:00:00+00:00"))
        os.utime(solids.entry(key), (1.0, 1.0))
    return keys


def test_a_database_made_before_use_was_recorded_reads_each_node_as_used_when_made(tmp_path):
    db = tmp_path / "data" / "db.sqlite"
    asyncio.run(Store(db_path=db, artifacts_dir=tmp_path / "a").init())
    with sqlite3.connect(db) as legacy:
        legacy.execute("ALTER TABLE nodes DROP COLUMN used_at")
        legacy.execute(
            "INSERT INTO nodes (key, kind, doc_json, created_at) VALUES (?, 'members', '{}', ?)",
            (KEY, "2001-02-03T04:05:06+00:00"),
        )
    migrated = Store(db_path=db, artifacts_dir=tmp_path / "a")
    asyncio.run(migrated.init())

    assert asyncio.run(migrated.get_node(KEY)).used_at == "2001-02-03T04:05:06+00:00"


def test_a_put_that_finds_its_solid_stored_marks_it_used(store, solids, tmp_path):
    stored = _store_solid(store, solids, _source(tmp_path / "a", {"solid.brep": b"b"}))
    asyncio.run(_used_at(store, stored.key, _LONG_AGO))

    _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"b"}))

    assert asyncio.run(store.get_node(stored.key)).used_at > _LONG_AGO


def test_the_unheld_nodes_are_those_no_one_holds_and_no_node_places(store, solids, tmp_path):
    loose, held, placed = _unused_for_long(store, solids, tmp_path, 3)
    asyncio.run(store.hold_node(held, "version:1"))
    asyncio.run(_member_of(store, "c" * 64, placed))

    assert [node.key for node in asyncio.run(store.unheld_nodes())] == ["c" * 64, loose]


def test_a_node_used_since_the_cutoff_is_not_forgotten(store, solids, tmp_path):
    _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    assert not asyncio.run(store.forget_node(KEY, unless_held=True, unused_since=_LONG_AGO))
    assert asyncio.run(store.get_node(KEY)) is not None


def test_unheld_solids_are_collected_least_recently_used_first_down_to_the_bound(
    store, solids, tmp_path
):
    keys = _unused_for_long(store, solids, tmp_path, 3)
    newest = {node.key: node.bytes for node in asyncio.run(store.unheld_nodes())}[keys[2]]

    assert _collect(store, solids, keep_bytes=newest) == keys[:2]
    assert [solids.entry(key) is None for key in keys] == [True, True, False]
    assert [node.key for node in asyncio.run(store.unheld_nodes())] == [keys[2]]


async def _never_used_since_made(store, key, made):
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "UPDATE nodes SET used_at = NULL, created_at = ? WHERE key = ?", (made, key)
        )
        await db.commit()


def test_a_solid_never_marked_used_takes_its_turn_from_when_it_was_made(store, solids, tmp_path):
    used, never = _unused_for_long(store, solids, tmp_path, 2)
    asyncio.run(_never_used_since_made(store, never, "2000-01-03T00:00:00+00:00"))
    bound = {node.key: node.bytes for node in asyncio.run(store.unheld_nodes())}[never]

    assert _collect(store, solids, keep_bytes=bound) == [used]
    assert solids.entry(never) is not None


def test_a_held_solid_is_never_collected(store, solids, tmp_path):
    (key,) = _unused_for_long(store, solids, tmp_path, 1)
    asyncio.run(store.hold_node(key, "catalog:bracket"))

    assert _collect(store, solids) == []
    assert solids.entry(key) is not None


def test_a_solid_used_within_the_grace_period_is_kept(store, solids, tmp_path):
    stored = _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))

    assert _collect(store, solids) == []
    assert solids.entry(stored.key) is not None


def test_a_node_with_no_files_is_collected_and_its_part_kept_under_the_bound(
    store, solids, tmp_path
):
    (part,) = _unused_for_long(store, solids, tmp_path, 1)
    asyncio.run(_member_of(store, "c" * 64, part))

    assert _collect(store, solids, keep_bytes=1 << 30) == ["c" * 64]
    assert asyncio.run(store.get_node("c" * 64)) is None
    assert solids.entry(part) is not None


def test_a_part_left_unplaced_by_a_collection_follows_its_node_past_the_bound(
    store, solids, tmp_path
):
    (part,) = _unused_for_long(store, solids, tmp_path, 1)
    asyncio.run(_member_of(store, "c" * 64, part))

    assert _collect(store, solids) == ["c" * 64, part]
    assert solids.entry(part) is None


def test_a_solid_a_put_finds_while_it_is_collected_is_kept(store, solids, tmp_path, monkeypatch):
    (key,) = _unused_for_long(store, solids, tmp_path, 1)
    listed = store.unheld_nodes

    async def listed_then_found():
        found = await listed()
        await store_solid(
            store,
            solids,
            _source(tmp_path / "again", {"solid.brep": b"b"}),
            recipe=_leaf(1),
            params=PARAMS,
            types=TYPES,
            built_on=TOOLCHAIN,
        )
        return found

    monkeypatch.setattr(store, "unheld_nodes", listed_then_found)

    assert _collect(store, solids) == []
    assert solids.entry(key) is not None


def test_a_node_held_once_it_was_listed_is_kept(store, solids, tmp_path, monkeypatch):
    # As a version keeping a build holds a members node already stored, which
    # marks no use of it.
    (key,) = _unused_for_long(store, solids, tmp_path, 1)
    listed = store.unheld_nodes

    async def listed_then_held():
        found = await listed()
        await store.hold_node(key, "version:1")
        return found

    monkeypatch.setattr(store, "unheld_nodes", listed_then_held)

    assert _collect(store, solids) == []
    assert solids.entry(key) is not None


def test_an_entry_with_no_rows_is_left_where_the_database_is_elsewhere(solids, tmp_path):
    elsewhere = Store(db_path=tmp_path / "elsewhere" / "db.sqlite", artifacts_dir=tmp_path / "a")
    asyncio.run(elsewhere.init())
    _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    os.utime(solids.entry(KEY), (1.0, 1.0))

    assert _collect(elsewhere, solids) == []
    assert solids.entry(KEY) is not None


def test_an_entry_with_no_rows_is_collected_once_old(store, solids, tmp_path):
    _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    os.utime(solids.entry(KEY), (1.0, 1.0))

    assert _collect(store, solids) == [KEY]
    assert solids.entry(KEY) is None


def test_an_entry_with_no_rows_is_kept_within_the_grace_period(store, solids, tmp_path):
    first, second = (
        _put(solids, _source(tmp_path / str(n), {"solid.brep": b"b"}), recipe=_leaf(n)).key
        for n in (1, 2)
    )
    # The newer of the two sorts first by key, so an order by key stops at it.
    fresh, old = sorted((first, second))
    os.utime(solids.entry(old), (1.0, 1.0))

    assert _collect(store, solids) == [old]
    assert solids.entry(fresh) is not None


#: A moment to collect at, a whole number of seconds after the epoch.
_NOW = 2_000_000_000.0


def test_an_entry_with_no_rows_exactly_a_grace_period_old_is_collected(store, solids, tmp_path):
    _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    at = int((_NOW - _GRACE) * 1_000_000_000)
    os.utime(solids.entry(KEY), ns=(at, at))

    collected = asyncio.run(collect(store, solids, grace=_GRACE, keep_bytes=0, now=lambda: _NOW))

    assert collected == [KEY]


def test_a_collection_asked_to_leave_entries_with_no_rows_leaves_them(store, solids, tmp_path):
    _put(solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    os.utime(solids.entry(KEY), (1.0, 1.0))

    left = asyncio.run(collect(store, solids, grace=_GRACE, keep_bytes=0, unrecorded=False))

    assert left == []
    assert solids.entry(KEY) is not None


def test_a_second_database_beside_the_solids_collects_none_of_the_entries_of_the_first(
    store, solids, tmp_path
):
    """Each would read the other's entries as having no rows."""
    assert _collect(store, solids) == []
    stored = _store_solid(store, solids, _source(tmp_path / "s", {"solid.brep": b"b"}))
    os.utime(solids.entry(stored.key), (1.0, 1.0))
    other = Store(db_path=tmp_path / "data" / "other.sqlite", artifacts_dir=tmp_path / "data" / "b")
    asyncio.run(other.init())

    assert _collect(other, solids) == []
    assert solids.entry(stored.key) is not None


async def _never_marked_used(store, key: str, made: str) -> None:
    async with aiosqlite.connect(store.db_path) as db:
        await db.execute(
            "INSERT INTO nodes (key, kind, doc_json, created_at, used_at)"
            " VALUES (?, 'members', '{}', ?, NULL)",
            (key, made),
        )
        await db.commit()


def _just_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def test_a_node_never_marked_used_is_kept_a_grace_period_from_when_it_was_made(store, solids):
    """As an engine from before use was recorded writes one into this database."""
    asyncio.run(_never_marked_used(store, KEY, _just_now()))

    assert _collect(store, solids) == []
    assert asyncio.run(store.get_node(KEY)) is not None


def test_a_node_never_marked_used_is_not_forgotten_as_unused_since_long_ago(store):
    asyncio.run(_never_marked_used(store, KEY, _just_now()))

    assert not asyncio.run(store.forget_node(KEY, unless_held=True, unused_since=_LONG_AGO))
    assert asyncio.run(store.get_node(KEY)) is not None


def test_a_file_where_an_entry_would_be_is_not_listed_as_one(solids):
    (solids.root / KEY[:2]).mkdir(parents=True)
    (solids.root / KEY[:2] / KEY).write_bytes(b"not an entry")

    assert solids.keys() == []


def test_an_entry_under_another_key_s_prefix_is_not_listed(solids):
    elsewhere = "00" if KEY[:2] != "00" else "01"
    (solids.root / elsewhere / KEY).mkdir(parents=True)

    assert solids.keys() == []


def test_a_store_refused_as_its_entry_was_retired_meanwhile_records_nothing(
    store, solids, tmp_path, monkeypatch
):
    _put(solids, _source(tmp_path / "a", {"solid.brep": b"first build"}))
    place = solids._place

    def retired_first(prefix, prepared):
        solids.retire(prepared.key)
        return place(prefix, prepared)

    monkeypatch.setattr(solids, "_place", retired_first)

    with pytest.raises(SolidRefused, match="retired while this put was made ready"):
        _store_solid(store, solids, _source(tmp_path / "b", {"solid.brep": b"second"}))

    assert asyncio.run(store.get_node(KEY)) is None


_ID = "a" * 32


@pytest.mark.parametrize("kind", ["fifo", "directory", "link", "dangling link"])
def test_a_mark_that_is_not_a_regular_file_names_no_database(solids, kind):
    """Without waiting: a FIFO would hold the read until something wrote to it."""
    mark = solids.root / "recorded-by"
    solids.root.mkdir(parents=True)
    if kind == "fifo":
        os.mkfifo(mark)
    elif kind == "directory":
        mark.mkdir()
    elif kind == "link":
        (solids.root.parent / "held").write_text(_ID)
        mark.symlink_to(solids.root.parent / "held")
    else:
        mark.symlink_to(solids.root.parent / "nowhere")
    answered = []
    asking = threading.Thread(target=lambda: answered.append(solids.recorded_by(_ID)), daemon=True)

    asking.start()
    asking.join(10)

    assert answered == [False]


def test_a_database_that_loses_the_race_to_the_mark_is_not_written_down(solids, monkeypatch):
    """As when two ask at once and both find no mark: the second to link it is refused."""
    assert solids.recorded_by(_ID)
    read = solid_store._mark_read
    found_none = [None]
    monkeypatch.setattr(
        solid_store, "_mark_read", lambda mark: found_none.pop() if found_none else read(mark)
    )

    assert not solids.recorded_by("b" * 32)
    assert read(solids.root / "recorded-by") == _ID


def test_what_a_mark_cut_short_leaves_is_swept(solids, monkeypatch):
    unlink = os.unlink
    kept = []
    monkeypatch.setattr(solid_store.os, "unlink", lambda path, **at: kept.append(path))
    assert solids.recorded_by(_ID)
    monkeypatch.setattr(solid_store.os, "unlink", unlink)
    (left,) = [solids.root / ".incoming" / name for name in kept]
    assert left.exists()

    solids.sweep(grace=0)

    assert not left.exists()


def test_a_root_linked_elsewhere_since_the_store_was_opened_is_not_marked(solids, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    solids.root.parent.mkdir(parents=True, exist_ok=True)
    solids.root.symlink_to(elsewhere)

    with pytest.raises(SolidRefused, match="no longer resolves"):
        solids.recorded_by(_ID)
    assert list(elsewhere.iterdir()) == []


def test_an_entry_under_a_linked_prefix_is_not_listed(solids, tmp_path):
    held = tmp_path / "held"
    (held / KEY).mkdir(parents=True)
    solids.root.mkdir(parents=True)
    (solids.root / KEY[:2]).symlink_to(held)

    assert solids.keys() == []


def test_a_failure_to_look_for_entries_with_no_rows_still_reports_what_was_collected(
    store, solids, tmp_path, monkeypatch, caplog
):
    (key,) = _unused_for_long(store, solids, tmp_path, 1)

    def unwritable(_database):
        raise OSError(errno.ENOSPC, "no space left on device")

    monkeypatch.setattr(solids, "recorded_by", unwritable)

    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        assert _collect(store, solids) == [key]
    assert "could not look for entries with no rows" in caplog.text


def test_a_node_that_cannot_be_collected_is_logged_and_the_rest_are(
    store, solids, tmp_path, monkeypatch, caplog
):
    failing, kept = _unused_for_long(store, solids, tmp_path, 2)
    real = solid_store.retire_solid

    async def retire(store, solids, key, **asked):
        if key == failing:
            raise OSError("the disk said no")
        return await real(store, solids, key, **asked)

    monkeypatch.setattr(solid_store, "retire_solid", retire)

    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        assert _collect(store, solids) == [kept]
    assert f"could not collect the node {failing}" in caplog.text


@pytest.mark.parametrize(
    "asked",
    [{"solid_store_grace_secs": 59.0}, {"solid_store_unheld_max_bytes": -1}],
    ids=["a-grace-shorter-than-a-minute", "a-bound-below-nothing"],
)
def test_a_collection_setting_out_of_its_range_is_refused(asked):
    with pytest.raises(ValueError):
        Settings(**asked)


# ---- the files that place a stored solid ---------------------------------------

_CORNERS = (0.0, -1.0, 0.0, 1.0, 1.0, 3.0)


def _with_a_step(solid, into, box=_CORNERS, step=True):
    """A measurement that also writes the solid's STEP and says the box it stands in."""
    if step:
        _write_in(into, "model.step", b"a STEP of " + solid)
    return Measurement(_FACTS, _meshes(solid, into), box)


def _complete(store, solids, key=KEY):
    return asyncio.run(complete_solid(store, solids, key, recipe=BOX, params=PARAMS, types=TYPES))


def test_an_entry_keeps_the_step_and_box_its_measurement_made_and_places_by_them(solids, tmp_path):
    solids.measure = _with_a_step
    stored = _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    into = tmp_path / "into"
    into.mkdir()

    placed = solids.placed(KEY, into)

    assert [f.name for f in stored.files] == [*sorted(LEVELS), "model.step", "solid.brep"]
    assert placed == Placed(6.0, ((0.0, -1.0, 0.0), (1.0, 1.0, 3.0)))
    assert {p.name: p.read_bytes() for p in into.iterdir()} == {
        "model.glb": _held(solids)["model.glb"],
        "model.step": b"a STEP of brep",
    }
    assert [blob.kind for blob in solid_store.blobs(KEY, stored.files, stored.meshes)].count(
        "step"
    ) == 1


def _step_written_at(time: bytes) -> bytes:
    """A STEP opening as the writer's does, its header saying it was written at ``time``."""
    return (
        b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('Open CASCADE Model'),'2;1');\n"
        b"FILE_NAME('the lid''s solid','" + time + b"',('Author'),(\n"
        b"    'Open CASCADE'),'Open CASCADE STEP processor 7.9','Cadless',\n  'Unknown');\n"
        b"FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));\nENDSEC;\nDATA;\n"
        b"#1 = PRODUCT('made 2026-12-31T03:22:44','',(#2));\nENDSEC;\nEND-ISO-10303-21;\n"
    )


def test_a_stored_step_says_no_time_it_was_written_at_and_is_recorded_as_it_is_stored(
    solids, tmp_path
):
    # The worker's clock at the first storing went into every kit placing the
    # solid, and made the same solid stored twice two different files.
    def measure(solid, into):
        _write_in(into, "model.step", _step_written_at(b"2026-12-31T03:22:44"))
        return Measurement(_FACTS, _meshes(solid, into), _CORNERS)

    solids.measure = measure
    stored = _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    into = tmp_path / "into"
    into.mkdir()

    # Placed only where the file is the one its record states the digest of.
    assert solids.placed(KEY, into) is not None

    kept = (into / "model.step").read_bytes()
    assert kept == _step_written_at(b"1970-01-01T00:00:00")
    [step] = [f for f in stored.files if f.name == "model.step"]
    assert (step.bytes, step.sha256) == (len(kept), hashlib.sha256(kept).hexdigest())


@pytest.mark.parametrize(
    "written",
    [
        b"a STEP of another writer, FILE_NAME('x','2026-12-31T03:22:44',",
        _step_written_at(b"2026-12-31 03:22:44"),
        b"\n" + _step_written_at(b"2026-12-31T03:22:44"),
    ],
    ids=["another header", "a time written another way", "not at the first byte"],
)
def test_a_step_that_does_not_open_as_the_writer_s_is_stored_as_it_was_written(
    solids, tmp_path, written, caplog
):
    def measure(solid, into):
        _write_in(into, "model.step", written)
        return Measurement(_FACTS, _meshes(solid, into), _CORNERS)

    solids.measure = measure
    with caplog.at_level(logging.WARNING, logger="cadless.solid_store"):
        _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))

    assert _held(solids)["model.step"] == written
    assert "its time is left in it" in caplog.text


@pytest.mark.parametrize(
    "given",
    [{"box": None}, {"step": False}, {"box": (1.0, 0.0, 0.0, 0.0, 1.0, 1.0)}],
    ids=["no box", "no step", "a box turned inside out"],
)
def test_a_step_and_a_box_are_kept_together_or_not_at_all(solids, tmp_path, given):
    solids.measure = lambda solid, into: _with_a_step(solid, into, **given)
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    into = tmp_path / "into"
    into.mkdir()

    assert "model.step" not in _held(solids)
    assert "box" not in json.loads(_held(solids)["meta.json"])
    assert solids.placed(KEY, into) is None
    assert list(into.iterdir()) == []


@pytest.mark.parametrize("name", ["model.glb", "model.step"])
def test_nothing_is_placed_by_a_file_that_is_not_the_one_its_record_names(solids, tmp_path, name):
    solids.measure = _with_a_step
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    kept = solids.entry(KEY) / name
    kept.write_bytes(bytes(len(kept.read_bytes())))
    into = tmp_path / "into"
    into.mkdir()

    assert solids.placed(KEY, into) is None
    assert list(into.iterdir()) == []


def test_an_entry_stored_without_them_has_its_step_and_box_made_once(store, solids, tmp_path):
    source = _source(tmp_path / "src", {"solid.brep": b"brep"})
    asyncio.run(
        store_solid(
            store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
        )
    )
    before = _held(solids)
    measured = []
    solids.measure = lambda solid, into: measured.append(solid) or _with_a_step(solid, into)

    assert _complete(store, solids) is True
    assert _complete(store, solids) is True

    # Measured once, of the entry's own solid; what was stored first stands.
    assert measured == [b"brep"]
    after = _held(solids)
    assert {
        name: data for name, data in after.items() if name not in ("meta.json", "model.step")
    } == {name: data for name, data in before.items() if name != "meta.json"}
    assert after["model.step"] == b"a STEP of brep"
    was, record = json.loads(before["meta.json"]), json.loads(after["meta.json"])
    assert record.pop("box") == list(_CORNERS)
    step = record["files"].pop("model.step")
    assert step == {
        "bytes": len(after["model.step"]),
        "sha256": hashlib.sha256(after["model.step"]).hexdigest(),
    }
    assert record == was
    into = tmp_path / "into"
    into.mkdir()
    assert solids.placed(KEY, into) == Placed(6.0, ((0.0, -1.0, 0.0), (1.0, 1.0, 3.0)))
    node = asyncio.run(store.get_node(KEY))
    assert sorted(blob.kind for blob in node.blobs) == ["brep", "glb", "glb", "glb", "step"]
    assert _left_incoming(solids) == []


def test_a_completion_cut_short_before_its_rows_has_them_written_by_the_next(
    store, solids, tmp_path, monkeypatch
):
    # The record is replaced first and the rows written after: cut between the
    # two, the entry kept its STEP and its rows never named it, since every
    # completion after that one found nothing lacking and left at once.
    source = _source(tmp_path / "src", {"solid.brep": b"brep"})
    asyncio.run(
        store_solid(
            store, solids, source, recipe=BOX, params=PARAMS, types=TYPES, built_on=TOOLCHAIN
        )
    )
    measured = []
    solids.measure = lambda solid, into: measured.append(solid) or _with_a_step(solid, into)
    record = store.record_solid_node

    async def cut(*args, **rows):
        raise OSError("cut short")

    monkeypatch.setattr(store, "record_solid_node", cut)
    with pytest.raises(OSError, match="cut short"):
        _complete(store, solids)
    assert "model.step" in _held(solids)
    assert "step" not in [blob.kind for blob in asyncio.run(store.get_node(KEY)).blobs]
    monkeypatch.setattr(store, "record_solid_node", record)

    assert _complete(store, solids) is True

    node = asyncio.run(store.get_node(KEY))
    assert sorted(blob.kind for blob in node.blobs) == ["brep", "glb", "glb", "glb", "step"]
    [step] = [blob for blob in node.blobs if blob.kind == "step"]
    assert step.sha256 == hashlib.sha256(_held(solids)["model.step"]).hexdigest()
    assert measured == [b"brep"]


def test_a_step_a_fill_cut_short_left_is_not_taken_for_the_solid_s(store, solids, tmp_path):
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    (solids.entry(KEY) / "model.step").write_bytes(b"left half written")
    solids.measure = _with_a_step
    into = tmp_path / "into"
    into.mkdir()

    assert solids.placed(KEY, into) is None
    assert _complete(store, solids) is True

    assert _held(solids)["model.step"] == b"a STEP of brep"


def test_an_entry_that_is_damaged_or_gone_is_not_filled_in(store, solids, tmp_path):
    solids.measure = _with_a_step
    assert _complete(store, solids) is False

    solids.measure = _measure
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    (solids.entry(KEY) / "lod1.glb").write_bytes(b"not the mesh recorded")
    solids.measure = _with_a_step
    before = _held(solids)

    assert _complete(store, solids) is False
    assert _held(solids) == before
    assert _left_incoming(solids) == []


def test_a_measurement_that_makes_no_step_fills_nothing_in(store, solids, tmp_path):
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    before = _held(solids)

    assert _complete(store, solids) is False
    assert _held(solids) == before
    assert _left_incoming(solids) == []


def test_files_made_of_one_solid_are_not_put_beside_another(solids, tmp_path):
    _put(solids, _source(tmp_path / "src", {"solid.brep": b"brep"}))
    solids.measure = _with_a_step
    lacking = solids._lacking(KEY)
    before = _held(solids)
    lacking.digest = "0" * 64
    prefix = os.open(solids.entry(KEY).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert solids._filled(prefix, lacking) is None
    finally:
        os.close(prefix)
        lacking.release()

    assert _held(solids) == before


# ---- several solids stored with one measurement --------------------------------


def _each(calls, answer=_with_a_step):
    """A stand-in that measures several solids in one go, each as ``answer`` measures
    one, and records the solids of each go."""

    def each(asked):
        calls.append([solid for solid, _into in asked])
        return [answer(solid, into) for solid, into in asked]

    return each


def _puts(tmp_path, count):
    return [
        {
            "source": _source(tmp_path / f"src-{n}", {"solid.brep": b"brep %d" % n}),
            "recipe": _leaf(n),
            "params": PARAMS,
            "types": TYPES,
            "built_on": TOOLCHAIN,
        }
        for n in range(count)
    ]


def _one_by_one(solid, into):
    pytest.fail("measured apart")


def _stored_in_time(monkeypatch, store, solids, puts, secs=20.0):
    """What storing ``puts`` together answers, or a failure where it has not ended in ``secs``.

    Each solid's thread waits for every other before any is measured, so one
    that never says it has come keeps them all, and the run, waiting for ever.
    Past ``secs`` the threads are let go and the test fails for it.
    """
    made, ended = [], []

    class Seen(solid_store._Together):
        def __init__(self, *given):
            super().__init__(*given)
            made.append(self)

    monkeypatch.setattr(solid_store, "_Together", Seen)

    def run():
        try:
            ended.append(asyncio.run(solid_store.store_solids(store, solids, puts)))
        except BaseException as raised:  # noqa: BLE001 - handed to the test's thread
            ended.append(raised)

    storing = threading.Thread(target=run, daemon=True)
    storing.start()
    storing.join(secs)
    if storing.is_alive():
        for together in made:
            while together._answers is None and together._asked:
                together.none()
        storing.join(secs)
        pytest.fail(f"solids stored together were still waiting for one another after {secs:g} s")
    if isinstance(ended[0], BaseException):
        raise ended[0]
    return ended[0]


def test_solids_stored_together_are_measured_in_one_go_each_its_own_copy(store, solids, tmp_path):
    calls = []
    solids.measure, solids.measure_each = _one_by_one, _each(calls)
    puts = _puts(tmp_path, 3)

    stored = asyncio.run(solid_store.store_solids(store, solids, puts))

    assert [sorted(call) for call in calls] == [[b"brep 0", b"brep 1", b"brep 2"]]
    assert [one.created for one in stored] == [True, True, True]
    for n, one in enumerate(stored):
        assert one.key == leaf_key(_leaf(n), PARAMS, TYPES, TOOLCHAIN)
        held = _held(solids, one.key)
        assert held["solid.brep"] == b"brep %d" % n
        assert held["model.step"] == b"a STEP of brep %d" % n
        assert asyncio.run(store.get_node(one.key)) is not None
    assert _left_incoming(solids) == []


def test_a_put_beside_solids_stored_together_does_not_wait_for_their_measurement(
    store, solids, tmp_path, monkeypatch
):
    # A kit's round holds the worker for as long as all its solids take, and
    # waits for the worker before that; a build saved meanwhile gives way after
    # a few seconds at the gate, and its version would be left with no solid.
    monkeypatch.setattr(solid_store, "_GATE_WAIT_SECS", 0.2)
    measuring, beside_is_stored = threading.Event(), threading.Event()

    def held(solid, into):
        measuring.set()
        beside_is_stored.wait(30)
        return _with_a_step(solid, into)

    solids.measure, solids.measure_each = _with_a_step, _each([], held)
    puts = _puts(tmp_path, 3)

    async def both():
        together = asyncio.create_task(solid_store.store_solids(store, solids, puts[:2]))
        try:
            assert await asyncio.to_thread(measuring.wait, 30)
            beside = await store_solid(
                store, solids, puts[2]["source"], **solid_store._asked(puts[2])
            )
            still_measuring = not together.done()
        finally:
            beside_is_stored.set()
        return await together, beside, still_measuring

    together, beside, still_measuring = asyncio.run(both())

    assert beside.created and still_measuring
    assert [one.created for one in together] == [True, True]
    assert sorted(key for key, _at in solids.keys()) == sorted(
        one.key for one in (*together, beside)
    )


def test_a_solid_already_stored_is_not_measured_with_the_rest(store, solids, tmp_path, monkeypatch):
    calls = []
    puts = _puts(tmp_path, 3)
    asyncio.run(store_solid(store, solids, puts[1]["source"], **solid_store._asked(puts[1])))
    solids.measure, solids.measure_each = _one_by_one, _each(calls)

    # In time: the one already stored asks for no measurement, and the rest
    # wait for it to say so.
    stored = _stored_in_time(monkeypatch, store, solids, puts)

    assert [sorted(call) for call in calls] == [[b"brep 0", b"brep 2"]]
    assert [one.created for one in stored] == [True, False, True]


def test_one_solid_refused_is_refused_alone_whenever_it_is_refused(store, solids, tmp_path):
    calls = []

    def refusing(solid, into):
        if solid == b"brep 1":
            return SolidRefused("the solid did not measure: no")
        return _with_a_step(solid, into)

    solids.measure, solids.measure_each = _one_by_one, _each(calls, refusing)
    puts = _puts(tmp_path, 4)
    puts[2]["built_on"] = None

    stored = asyncio.run(solid_store.store_solids(store, solids, puts))

    # The one built on no toolchain is refused before anything is measured,
    # and keeps none of the rest waiting for it.
    assert [sorted(call) for call in calls] == [[b"brep 0", b"brep 1", b"brep 3"]]
    assert [type(one).__name__ for one in stored] == [
        "Stored",
        "SolidRefused",
        "SolidRefused",
        "Stored",
    ]
    assert "did not measure: no" in str(stored[1])
    assert _left_incoming(solids) == []


@pytest.mark.parametrize(
    ("each", "said"),
    [
        (lambda asked: [], "the solids measured are not the solids sent"),
        (lambda asked: 1 / 0, "the solids could not be measured: division by zero"),
    ],
    ids=["fewer answers than solids", "it raised"],
)
def test_a_measurement_of_several_that_answers_for_none_refuses_them_all(
    store, solids, tmp_path, each, said
):
    solids.measure, solids.measure_each = _one_by_one, each

    stored = asyncio.run(solid_store.store_solids(store, solids, _puts(tmp_path, 2)))

    assert [str(one) for one in stored] == [said, said]
    assert _left_incoming(solids) == []
    assert solids.keys() == []


def _said_of_each(monkeypatch, said):
    """Stand in for the worker: each request is answered by ``said`` of its solids,
    and the requests made are returned as they come."""
    requests = []

    def measure_each(sent, part, *, into, levels, config, kit):
        requests.append((list(sent), list(into), kit))
        return [said(solid, len(sent)) for solid in sent]

    monkeypatch.setattr(solid_store, "measure_each", measure_each)
    return requests


_MEASURED = ExecResult(True, volume=6.0, bbox=(1.0, 2.0, 3.0), manifold=True, levels=_LEVELS_SAID)


def test_a_solid_not_measured_in_company_is_measured_once_more_alone(monkeypatch):
    # The solids of a request share one clock and the worker's processors: a
    # solid cut by it, or never started on it, measures by itself, and was
    # refused, and its kit's import with it.
    cut = ExecResult(False, "the clock ran out before this solid was measured", timed_out=True)
    requests = _said_of_each(
        monkeypatch, lambda solid, company: cut if solid == b"slow" and company > 1 else _MEASURED
    )

    answers = each_on_the_worker(_no_worker())([(b"a", 7), (b"slow", 8), (b"b", 9)])

    assert [type(answer).__name__ for answer in answers] == ["Measurement"] * 3
    assert requests == [([b"a", b"slow", b"b"], [7, 8, 9], True), ([b"slow"], [8], True)]


def test_a_solid_that_does_not_measure_alone_either_is_refused_with_what_was_said_then(
    monkeypatch,
):
    requests = _said_of_each(
        monkeypatch,
        lambda solid, company: (
            ExecResult(False, f"said among {company}") if solid == b"bad" else _MEASURED
        ),
    )

    answers = each_on_the_worker(_no_worker())([(b"a", 7), (b"bad", 8)])

    assert type(answers[0]).__name__ == "Measurement"
    assert str(answers[1]) == "the solid did not measure: said among 1"
    assert [sent for sent, _into, _kit in requests] == [[b"a", b"bad"], [b"bad"]]


def test_a_solid_sent_alone_is_not_sent_again(monkeypatch):
    requests = _said_of_each(monkeypatch, lambda solid, company: ExecResult(False, "no"))

    [answer] = each_on_the_worker(_no_worker())([(b"bad", 7)])

    assert str(answer) == "the solid did not measure: no"
    assert len(requests) == 1


def test_solids_no_worker_took_are_not_sent_again(monkeypatch):
    # Nothing was measured, in company or otherwise: asking once more for each
    # would hold a kit's import a request a solid on a worker that is not there.
    away = ExecResult(False, "worker unreachable", unavailable=True)
    requests = _said_of_each(monkeypatch, lambda solid, company: away)

    answers = each_on_the_worker(_no_worker())([(b"a", 7), (b"b", 8)])

    assert [str(answer) for answer in answers] == [
        "no worker measured the solid: worker unreachable"
    ] * 2
    assert len(requests) == 1


def test_with_no_way_to_measure_several_each_is_stored_in_turn(store, solids, tmp_path):
    measured = []
    solids.measure = lambda solid, into: measured.append(solid) or _with_a_step(solid, into)
    puts = _puts(tmp_path, 2)
    puts.append({**puts[0], "built_on": None})

    stored = asyncio.run(solid_store.store_solids(store, solids, puts))

    assert measured == [b"brep 0", b"brep 1"]
    assert [type(one).__name__ for one in stored] == ["Stored", "Stored", "SolidRefused"]
