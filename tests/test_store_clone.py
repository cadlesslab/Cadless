"""Deep project-clone tests (catalog Clone action)."""

import asyncio
from pathlib import Path

import pytest

from cadless.store import PieceMissing, Store


def run(coro):
    return asyncio.run(coro)


def _store(tmp_path: Path) -> Store:
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")


def test_clone_copies_versions_artifacts_chat_and_current(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        p = await s.create_project("House X")
        sess = await s.get_or_create_session(p.id)

        v1 = await s.add_version(p.id, "slab", "result = 1", ok=True, volume=1.0, bbox=(1, 1, 1))
        # give v1 a glb artifact on disk
        g1 = Path(s.version_artifact_dir(v1.id)) / "model.glb"
        g1.write_bytes(b"GLB-ONE")
        await s.add_artifact(v1.id, "glb", str(g1))
        await s.add_message(sess.id, "user", "make a slab")
        await s.add_message(sess.id, "assistant", "done", version_id=v1.id)

        v2 = await s.add_version(
            p.id,
            "walls",
            "result = 2",
            ok=True,
            volume=2.0,
            bbox=(1, 1, 2),
            parent_version_id=v1.id,
        )
        g2 = Path(s.version_artifact_dir(v2.id)) / "model.glb"
        g2.write_bytes(b"GLB-TWO")
        await s.add_artifact(v2.id, "glb", str(g2))
        await s.add_message(sess.id, "user", "add walls")
        await s.add_message(sess.id, "assistant", "done", version_id=v2.id)
        await s.set_current_version(p.id, v2.id)

        # a forge-loser candidate row must NOT be copied
        await s.add_version(p.id, "loser", "result = 9", ok=True, candidate_of_version_id=v2.id)

        clone = await s.clone_project(p.id, name="House X (copy)")
        assert clone is not None and clone.id != p.id
        assert clone.name == "House X (copy)"

        cvs = await s.list_versions(clone.id)
        assert [v.prompt for v in cvs] == ["slab", "walls"]  # candidate skipped
        # version chain remapped to the clone's own ids
        assert cvs[0].parent_version_id is None
        assert cvs[1].parent_version_id == cvs[0].id
        # current points at the cloned final version
        assert (await s.get_project(clone.id)).current_version_id == cvs[1].id

        # artifacts copied to the clone's own dirs (distinct path, same bytes)
        ca = await s.get_artifact(cvs[1].id, "glb")
        assert ca is not None
        assert ca.path != str(g2)
        assert Path(ca.path).read_bytes() == b"GLB-TWO"

        # full chat history copied, version_id remapped
        csess = await s.get_or_create_session(clone.id)
        msgs = await s.list_messages(csess.id)
        assert [m.content for m in msgs] == ["make a slab", "done", "add walls", "done"]
        assert msgs[1].version_id == cvs[0].id and msgs[3].version_id == cvs[1].id

        # source untouched
        assert len(await s.list_versions(p.id)) == 3  # 2 main + 1 candidate

    run(go())


def test_clone_records_derived_from_project_id(tmp_path):
    """Provenance (#22): a clone remembers the project it was copied from."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        p = await s.create_project("Baseline")
        assert p and (await s.get_project(p.id)).derived_from_project_id is None

        clone = await s.clone_project(p.id)
        assert clone.derived_from_project_id == p.id
        assert clone.name == "Baseline (copy)"
        # Round-trips through get/list.
        assert (await s.get_project(clone.id)).derived_from_project_id == p.id

    run(go())


def test_clone_missing_project_returns_none(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        assert await s.clone_project(9999) is None

    run(go())


def test_a_clone_keeps_the_times_of_the_versions_and_messages_it_copies(tmp_path):
    # Which earlier messages back a requested size is read off these times: a copy
    # stamped now would count every copied message as written after its model.
    async def go():
        s = _store(tmp_path)
        await s.init()
        p = await s.create_project("Box")
        sess = await s.get_or_create_session(p.id)
        await s.add_message(sess.id, "user", "a box 300 x 200 x 100 mm")
        v = await s.add_version(p.id, "box", "result = 1", ok=True, volume=1.0, bbox=(1, 1, 1))
        await s.add_message(sess.id, "assistant", "done", version_id=v.id)
        await s.set_current_version(p.id, v.id)

        clone = await s.clone_project(p.id)
        copied = await s.list_messages((await s.get_or_create_session(clone.id)).id)

        assert [x.created_at for x in await s.list_versions(clone.id)] == [v.created_at]
        assert [m.created_at for m in copied] == [
            m.created_at for m in await s.list_messages(sess.id)
        ]

    run(go())


def _kit_missing_its_arm(s):
    """A project of three stl pieces, base, arm and lid, whose arm has no file."""

    async def go():
        p = await s.create_project("Kit")
        parts = [
            {"index": n, "name": name, "path": ["kit"], "color": None}
            for n, name in enumerate(["base", "arm", "lid"])
        ]
        v = await s.add_version(p.id, "a kit", "result = 1", ok=True, parts=parts)
        await s.set_current_version(p.id, v.id)
        d = Path(s.version_artifact_dir(v.id))
        for n in range(3):
            f = d / f"model_p{n}.stl"
            f.write_bytes(bytes([n]) * 84)
            await s.add_artifact(v.id, "stl", str(f))
        (d / "model_p1.stl").unlink()
        return p.id

    return go()


def test_a_clone_refuses_a_model_missing_one_of_its_pieces(tmp_path):
    # Copied without the arm, the lid would be filed as piece 1, which the
    # copied parts record names the arm.
    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await _kit_missing_its_arm(s)
        with pytest.raises(PieceMissing) as refused:
            await s.clone_project(pid)
        assert (refused.value.kind, refused.value.part, refused.value.pieces) == ("stl", 1, 3)

    run(go())


def test_a_refused_clone_writes_nothing_at_all(tmp_path):
    # Every piece is looked for before the copy is begun, so a refusal known in
    # advance never makes a project, not even one deleted again afterwards.
    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await _kit_missing_its_arm(s)
        made = []
        create_project = s.create_project

        async def recording(*args, **kwargs):
            project = await create_project(*args, **kwargs)
            made.append(project.id)
            return project

        s.create_project = recording
        with pytest.raises(PieceMissing):
            await s.clone_project(pid)
        assert made == []

    run(go())


def test_a_clone_leaves_out_a_missing_file_of_a_kind_held_in_one(tmp_path):
    # One file of its kind renumbers nothing when it is left out, so the copy is
    # made without it.
    async def go():
        s = _store(tmp_path)
        await s.init()
        p = await s.create_project("Bracket")
        v = await s.add_version(p.id, "a bracket", "result = 1", ok=True)
        await s.set_current_version(p.id, v.id)
        d = Path(s.version_artifact_dir(v.id))
        for name, kind in (("model.stl", "stl"), ("thumbnail.png", "thumbnail")):
            (d / name).write_bytes(b"x" * 84)
            await s.add_artifact(v.id, kind, str(d / name))
        (d / "model.stl").unlink()
        clone = await s.clone_project(p.id)
        copied = (await s.list_versions(clone.id))[0]
        assert [a.kind for a in await s.list_artifacts(copied.id)] == ["thumbnail"]

    run(go())


def test_a_clone_refuses_a_guide_missing_one_of_its_frames(tmp_path):
    # A guide's frames are numbered files too, each shown beside its step, so a
    # missing one would put every later frame beside the step before its own.
    async def go():
        s = _store(tmp_path)
        await s.init()
        p = await s.create_project("Kit")
        v = await s.add_version(p.id, "a kit", "result = 1", ok=True)
        d = Path(s.version_artifact_dir(v.id))
        for n in range(3):
            (d / f"guide_f{n}.png").write_bytes(bytes([n]) * 8)
            await s.add_artifact(v.id, "guide", str(d / f"guide_f{n}.png"))
        (d / "guide_f1.png").unlink()
        with pytest.raises(PieceMissing) as refused:
            await s.clone_project(p.id)
        assert (refused.value.kind, refused.value.part) == ("guide", 1)

    run(go())


def test_a_piece_gone_once_the_copy_has_begun_stops_it_and_leaves_nothing(tmp_path):
    # Looked for and found, then gone before it is copied: stopped rather than
    # going on to file the lid as the arm.
    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await _kit_missing_its_arm(s)
        source = (await s.list_versions(pid))[0]
        arm = Path(s.version_artifact_dir(source.id)) / "model_p1.stl"
        arm.write_bytes(bytes([1]) * 84)
        before = [p.id for p in await s.list_projects()]
        add_version = s.add_version

        async def then_lose_the_arm(*args, **kwargs):
            made = await add_version(*args, **kwargs)
            arm.unlink(missing_ok=True)
            return made

        s.add_version = then_lose_the_arm
        with pytest.raises(PieceMissing):
            await s.clone_project(pid)
        assert [p.id for p in await s.list_projects()] == before

    run(go())


def test_a_clone_that_fails_once_begun_leaves_nothing_behind(tmp_path, monkeypatch):
    # A file can go between being looked for and being copied, and a copy can
    # fail for its own reasons; either way half a project is not left behind.
    import cadless.store as module

    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await _kit_missing_its_arm(s)
        arm = Path(s.version_artifact_dir((await s.list_versions(pid))[0].id)) / "model_p1.stl"
        arm.write_bytes(bytes([1]) * 84)
        before = [p.id for p in await s.list_projects()]

        def failing(source, held, name):
            raise OSError("the disk is full")

        monkeypatch.setattr(module, "copy_new", failing)
        with pytest.raises(OSError):
            await s.clone_project(pid)
        assert [p.id for p in await s.list_projects()] == before

    run(go())


def test_a_clone_does_not_write_through_a_link_in_its_new_version_s_place(tmp_path, monkeypatch):
    """A file copied into a new version is made there, not written into wherever a
    link already at its name points."""
    secret = tmp_path / "secret"
    secret.write_bytes(b"kept")

    async def go():
        s = _store(tmp_path)
        await s.init()
        p = await s.create_project("House X")
        v1 = await s.add_version(p.id, "slab", "result = 1", ok=True, volume=1.0, bbox=(1, 1, 1))
        glb = Path(s.version_artifact_dir(v1.id)) / "model.glb"
        glb.write_bytes(b"GLB-ONE")
        await s.add_artifact(v1.id, "glb", str(glb))
        made = s.version_artifact_dir

        def planted(version_id):
            directory = made(version_id)
            name = Path(directory) / "model.glb"
            if version_id != v1.id and not name.is_symlink():
                name.symlink_to(secret)
            return directory

        monkeypatch.setattr(s, "version_artifact_dir", planted)
        with pytest.raises(FileExistsError):
            await s.clone_project(p.id)

    run(go())
    assert secret.read_bytes() == b"kept"


def test_a_clone_does_not_copy_into_a_link_in_place_of_its_new_version_s_directory(
    tmp_path, monkeypatch
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    async def go():
        s = _store(tmp_path)
        await s.init()
        p = await s.create_project("House X")
        v1 = await s.add_version(p.id, "slab", "result = 1", ok=True, volume=1.0, bbox=(1, 1, 1))
        glb = Path(s.version_artifact_dir(v1.id)) / "model.glb"
        glb.write_bytes(b"GLB-ONE")
        await s.add_artifact(v1.id, "glb", str(glb))
        made = s.version_artifact_dir

        def swapped(version_id):
            directory = Path(made(version_id))
            if version_id != v1.id and not directory.is_symlink():
                directory.rename(tmp_path / f"moved-{version_id}")
                directory.symlink_to(elsewhere)
            return str(directory)

        monkeypatch.setattr(s, "version_artifact_dir", swapped)
        with pytest.raises(OSError):
            await s.clone_project(p.id)

    asyncio.run(go())
    assert list(elsewhere.iterdir()) == []
