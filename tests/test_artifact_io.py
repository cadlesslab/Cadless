"""Copying a build's exports into a version's artifact directory.

The ordinal an artifact row receives is decided by the order the rows are written,
so the order this module produces is not a presentation detail -- it *is* the
numbering, and getting it wrong files a part under another part's address without
raising anything.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import cadless.exporters
from backend.app import create_app
from backend.artifact_io import (
    GUIDE_KIND,
    copy_and_register,
    exported_parts,
    guide_frames,
    refile,
)
from cadless.exporters import EXPORTERS
from cadless.staging import StagingRefused
from cadless.store import Store


def _touch(directory: Path, *names: str) -> None:
    for name in names:
        (directory / name).write_bytes(b"x")


def test_the_reader_has_one_definition_and_this_module_re_exports_it():
    """Three callers ask what a build wrote, and they must get the same answer.

    A second copy here would stay individually correct while drifting from the
    pattern beside the writer -- a part dropped or filed under another's number,
    which nothing raises on. Identity is what rules that out; the behavioural
    tests below cannot, because a duplicate would satisfy them too.
    """
    assert exported_parts is cadless.exporters.exported_parts


def test_parts_are_ordered_by_number_not_by_name(tmp_path):
    """Ten parts is where a lexicographic sort starts lying: as text ``model_p10``
    comes before ``model_p2``, and this order is the ordinal each file is filed
    under, so the mistake is silent at every layer below it."""
    _touch(tmp_path, *[f"model_p{i}.stl" for i in range(12)])

    names = [p.name for p in exported_parts(tmp_path, "stl")]

    assert names == [f"model_p{i}.stl" for i in range(12)]


def test_a_single_part_build_is_found_under_the_plain_name(tmp_path):
    _touch(tmp_path, "model.stl")

    assert [p.name for p in exported_parts(tmp_path, "stl")] == ["model.stl"]


def test_a_name_carrying_no_number_is_skipped_rather_than_guessed_at(tmp_path):
    """Anything else files it under an ordinal that belongs to a real part."""
    _touch(tmp_path, "model_p0.stl", "model_pX.stl", "model_p1.stl")

    names = [p.name for p in exported_parts(tmp_path, "stl")]

    assert names == ["model_p0.stl", "model_p1.stl"]


def test_the_plain_name_wins_where_both_namings_are_present(tmp_path):
    """A directory holding both is a build written over another's leftovers, and
    the export step is responsible for not leaving them. Pinned anyway, because
    the early return above is only the right answer while that holds -- if it
    stops holding, this is what the reader silently gets.
    """
    _touch(tmp_path, "model.stl", "model_p0.stl", "model_p1.stl")

    assert [p.name for p in exported_parts(tmp_path, "stl")] == ["model.stl"]


def test_only_the_kind_asked_for_comes_back(tmp_path):
    _touch(tmp_path, "model_p0.stl", "model_p0.step")

    assert [p.name for p in exported_parts(tmp_path, "step")] == ["model_p0.step"]


def test_guide_frames_are_ordered_by_number_not_by_name(tmp_path):
    """The same trap as the ten-parts case above, for the guide's own naming:
    as text ``guide_f10`` sorts before ``guide_f2``, and this order is the
    ordinal each frame is filed under."""
    _touch(tmp_path, *[f"guide_f{i}.png" for i in range(12)])

    names = [p.name for p in guide_frames(tmp_path)]

    assert names == [f"guide_f{i}.png" for i in range(12)]


def test_a_guide_frame_carrying_no_number_is_skipped_rather_than_guessed_at(tmp_path):
    _touch(tmp_path, "guide_f0.png", "guide_fX.png", "guide_f1.png")

    names = [p.name for p in guide_frames(tmp_path)]

    assert names == ["guide_f0.png", "guide_f1.png"]


@pytest.fixture
def store(tmp_path):
    """Brought up through the app's lifespan, which is what creates the schema."""
    s = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=s)):
        yield s


def test_every_part_reaches_the_store_under_its_own_ordinal(store, tmp_path):
    """The whole point of the funnel: N files become N rows, numbered in the order
    the filenames say, so ``model_p3.stl`` is the artifact addressed as part 3."""
    src = tmp_path / "staging"
    src.mkdir()
    _touch(src, *[f"model_p{i}.stl" for i in range(4)])

    async def _run() -> list:
        project = await store.create_project("P")
        version = await store.add_version(project.id, "a shelf", "result=1", ok=True)
        await copy_and_register(store, version.id, src)
        return await store.list_artifacts(version.id)

    rows = asyncio.run(_run())

    stl = sorted((a for a in rows if a.kind == "stl"), key=lambda a: a.part)
    assert [a.part for a in stl] == [0, 1, 2, 3]
    assert [Path(a.path).name for a in stl] == [f"model_p{i}.stl" for i in range(4)]


def test_guide_frames_reach_the_store_though_guide_is_not_an_exported_kind(store, tmp_path):
    """The reason the funnel carries a second loop at all: ``guide`` is
    deliberately absent from ``EXPORTERS``, so the ``for kind in EXPORTERS`` loop
    above would never visit these files on its own -- they would be written to
    disk and then silently never registered, never found by a reader."""
    assert GUIDE_KIND not in EXPORTERS
    src = tmp_path / "staging"
    src.mkdir()
    _touch(src, "model.stl")
    _touch(src, *[f"guide_f{i}.png" for i in range(3)])

    async def _run() -> tuple[int, list]:
        project = await store.create_project("P")
        version = await store.add_version(project.id, "a shelf", "result=1", ok=True)
        written = await copy_and_register(store, version.id, src)
        rows = await store.list_artifacts(version.id)
        return written, rows

    written, rows = asyncio.run(_run())

    guide = sorted((a for a in rows if a.kind == "guide"), key=lambda a: a.part)
    assert [a.part for a in guide] == [0, 1, 2]
    assert [Path(a.path).name for a in guide] == [f"guide_f{i}.png" for i in range(3)]
    assert written == 4  # the one stl part plus the three guide frames


def _copy_in(store, src: Path) -> tuple[int, list]:
    async def _run() -> tuple[int, list]:
        project = await store.create_project("P")
        version = await store.add_version(project.id, "a shelf", "result=1", ok=True)
        written = await copy_and_register(store, version.id, src)
        return written, await store.list_artifacts(version.id)

    return asyncio.run(_run())


def test_the_assembly_motion_reaches_the_store_as_one_file_of_its_own_kind(store, tmp_path):
    """One file for the whole build, filed as part 0 of its own kind.

    It is no more an exported format than a guide frame is, so the exporters'
    loop never visits it; without a step of its own it would be written beside
    the exports and then never registered, and the viewport would find nothing
    to play.
    """
    src = tmp_path / "staging"
    src.mkdir()
    _touch(src, "model_p0.stl", "model_p1.stl", "assembly.json")

    written, rows = _copy_in(store, src)

    motion = [(a.part, Path(a.path).name) for a in rows if a.kind == "assembly"]
    assert motion == [(0, "assembly.json")]
    assert written == 3  # the two stl parts plus the motion


def test_the_whole_assembly_files_reach_the_store_as_part_0_of_their_kinds(store, tmp_path):
    """Beside the motion file and not mistaken for it: each is its own kind."""
    src = tmp_path / "staging"
    src.mkdir()
    _touch(src, "model_p0.stl", "model_p1.stl", "assembly.json", "assembly.glb", "assembly.step")

    written, rows = _copy_in(store, src)

    whole = sorted((a.kind, a.part, Path(a.path).name) for a in rows if a.kind != "stl")
    assert whole == [
        ("assembly", 0, "assembly.json"),
        ("assembly_glb", 0, "assembly.glb"),
        ("assembly_step", 0, "assembly.step"),
    ]
    assert written == 5


def test_each_solid_s_files_reach_the_store_under_the_solid_s_number(store, tmp_path):
    """A part names the solid it places by number, so the files of solid n are
    filed as part n of their kinds, ten past two as everywhere a number is read."""
    src = tmp_path / "staging"
    src.mkdir()
    solids = [*(f"solid_{n}.glb" for n in range(12)), *(f"solid_{n}.step" for n in range(12))]
    _touch(src, "model_p0.stl", *solids)

    written, rows = _copy_in(store, src)

    for kind, suffix in (("solid_glb", "glb"), ("solid_step", "step")):
        kept = sorted((a.part, Path(a.path).name) for a in rows if a.kind == kind)
        assert kept == [(n, f"solid_{n}.{suffix}") for n in range(12)]
    assert written == 25


def test_solid_files_with_a_gap_in_their_numbers_are_none_of_them_filed(store, tmp_path):
    """Filed past a gap, solid 2 would be part 1 of its kind and every part
    placing it would place another solid."""
    src = tmp_path / "staging"
    src.mkdir()
    _touch(src, "model_p0.stl", "solid_0.glb", "solid_2.glb", "solid_0.step", "solid_1.step")

    _, rows = _copy_in(store, src)

    assert [a for a in rows if a.kind == "solid_glb"] == []
    assert sorted(a.part for a in rows if a.kind == "solid_step") == [0, 1]


def test_a_build_with_no_assembly_motion_registers_none(store, tmp_path):
    src = tmp_path / "staging"
    src.mkdir()
    _touch(src, "model.stl")

    _, rows = _copy_in(store, src)

    assert [a for a in rows if a.kind == "assembly"] == []


@pytest.mark.parametrize(
    ("name", "points_at"),
    # A part, and the motion, linked to a device that is no plain file either:
    # neither is skipped, as though nothing were there, nor filed.
    [("model.stl", "secret.txt"), ("assembly.json", "/dev/null")],
)
def test_a_link_where_a_build_s_file_should_be_is_not_filed_through(
    store, tmp_path, name, points_at
):
    src = tmp_path / "staging"
    src.mkdir()
    (tmp_path / "secret.txt").write_text("not the build's")
    (src / name).symlink_to(tmp_path / points_at)

    async def _run() -> tuple[int, list]:
        project = await store.create_project("P")
        version = await store.add_version(project.id, "a shelf", "result=1", ok=True)
        with pytest.raises(StagingRefused, match=rf"^{re.escape(name)} "):
            await copy_and_register(store, version.id, src)
        return version.id, await store.list_artifacts(version.id)

    version_id, rows = asyncio.run(_run())

    assert rows == []
    assert not any(Path(store.version_artifact_dir(version_id)).iterdir())


def test_a_rerun_s_file_is_refiled_in_place_of_the_earlier_one(tmp_path):
    build, dest = tmp_path / "build", tmp_path / "dest"
    build.mkdir()
    dest.mkdir()
    (dest / "model.stl").write_bytes(b"earlier")
    (build / "model.stl").write_bytes(b"rebuilt")

    assert refile(build / "model.stl", dest).read_bytes() == b"rebuilt"


def test_a_rerun_s_link_is_not_refiled_through_and_the_earlier_file_stays(tmp_path):
    build, dest = tmp_path / "build", tmp_path / "dest"
    build.mkdir()
    dest.mkdir()
    (dest / "model.stl").write_bytes(b"earlier")
    secret = tmp_path / "secret.txt"
    secret.write_text("not the build's")
    (build / "model.stl").symlink_to(secret)

    with pytest.raises(StagingRefused, match=r"^model\.stl "):
        refile(build / "model.stl", dest)

    assert [p.name for p in dest.iterdir()] == ["model.stl"]
    assert (dest / "model.stl").read_bytes() == b"earlier"


def test_only_the_writer_s_own_spelling_of_a_part_or_a_frame_is_filed(tmp_path):
    # A leading zero, another script's digit or a trailing newline would read as
    # a part the writer already wrote, or as one it never writes.
    for name in ("model_p0.stl", "model_p1.stl", "model_p01.stl", "model_p\u0661.stl"):
        (tmp_path / name).write_bytes(b"part")
    (tmp_path / "model_p1\n.stl").write_bytes(b"part")
    for name in ("guide_f0.png", "guide_f00.png", "guide_f1\n.png"):
        (tmp_path / name).write_bytes(b"frame")

    assert [p.name for p in exported_parts(tmp_path, "stl")] == ["model_p0.stl", "model_p1.stl"]
    assert [p.name for p in guide_frames(tmp_path)] == ["guide_f0.png"]


def test_a_rerun_s_file_is_not_refiled_into_a_link_in_place_of_its_directory(tmp_path):
    build, elsewhere = tmp_path / "build", tmp_path / "elsewhere"
    build.mkdir()
    elsewhere.mkdir()
    (build / "model.stl").write_bytes(b"rebuilt")
    (tmp_path / "dest").symlink_to(elsewhere)

    with pytest.raises(OSError):
        refile(build / "model.stl", tmp_path / "dest")

    assert list(elsewhere.iterdir()) == []
