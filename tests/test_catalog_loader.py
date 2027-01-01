"""Loader tests (catalog Phase 1). asyncio.run + tmp_path; no build123d.

The loader never executes step code, so step files can hold any text and
artifacts can be tiny dummy bytes.
"""

import asyncio
import json
import logging
import shutil
import threading
from pathlib import Path

import pytest

from cadless.catalog import ledger as ledger_module
from cadless.catalog.holders import SHARED
from cadless.catalog.ledger import Ledger, LedgerBusy
from cadless.catalog.loader import (
    clear_all,
    clear_house,
    list_state,
    load_all,
    load_house,
)
from cadless.store import Store


def run(coro):
    return asyncio.run(coro)


def _store(tmp_path: Path) -> Store:
    return Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "arts")


def _write_house(catalog_dir: Path, house_id: str, n_steps: int) -> Path:
    house = catalog_dir / house_id
    (house / "steps").mkdir(parents=True, exist_ok=True)
    steps = []
    for i in range(1, n_steps + 1):
        (house / "steps" / f"{i:02d}.py").write_text(f"result = {i}\n")
        art = house / "artifacts" / f"{i:02d}"
        art.mkdir(parents=True, exist_ok=True)
        (art / "model.step").write_text("ISO-STEP")
        (art / "model.glb").write_bytes(b"glTF-bytes")
        steps.append(
            {
                "index": i,
                "instruction": f"do step {i}",
                "code": f"steps/{i:02d}.py",
                "artifacts": {
                    "step": f"artifacts/{i:02d}/model.step",
                    "glb": f"artifacts/{i:02d}/model.glb",
                },
            }
        )
    (house / "manifest.json").write_text(
        json.dumps({"id": house_id, "name": f"Name {house_id}", "steps": steps})
    )
    return house


def test_load_creates_project_versions_artifacts_chat(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 3)

        pid = await load_house(s, led, house)
        assert pid is not None

        versions = await s.list_versions(pid)
        assert [v.prompt for v in versions] == ["do step 1", "do step 2", "do step 3"]
        # parent chain
        assert versions[0].parent_version_id is None
        assert versions[1].parent_version_id == versions[0].id
        assert versions[2].parent_version_id == versions[1].id
        # artifacts on the last version
        arts = await s.list_artifacts(versions[-1].id)
        assert {a.kind for a in arts} == {"step", "glb"}
        # current version is the last step
        assert (await s.get_project(pid)).current_version_id == versions[-1].id
        # chat replay: 2 messages per step
        session = await s.get_or_create_session(pid)
        msgs = await s.list_messages(session.id)
        assert len(msgs) == 6
        # ledger recorded
        assert await s.project_id_for_catalog_item("h1") == pid

    run(go())


def test_load_is_idempotent(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        pid = await load_house(s, led, house)
        again = await load_house(s, led, house)
        assert again is None
        assert len(await s.list_projects()) == 1
        assert pid is not None

    run(go())


def test_clear_removes_only_catalog_projects(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        pid = await load_house(s, led, house)
        mine = await s.create_project("my own project")

        assert await clear_house(s, led, "h1", holder=SHARED) is True
        assert await s.get_project(pid) is None
        assert led.get("h1") is None
        # artifact dir for a removed version is gone
        assert not (tmp_path / "arts" / str(pid)).exists()
        # user project survives clear_all
        await clear_all(s, led)
        assert await s.get_project(mine.id) is not None

    run(go())


def test_clear_self_heals_stale_ledger(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        pid = await load_house(s, led, house)
        await s.delete_project(pid)  # project gone behind the ledger's back
        assert await clear_house(s, led, "h1", holder=SHARED) is True
        assert led.get("h1") is None

    run(go())


def test_reload_recreates(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        pid1 = await load_house(s, led, house)
        pid2 = await load_house(s, led, house, reload=True)
        assert pid2 is not None and pid2 != pid1
        assert list(led.entries()) == ["h1"]
        assert len(await s.list_projects()) == 1

    run(go())


def test_load_extracts_params_block_onto_versions(tmp_path):
    """A step whose code declares a ``params`` block becomes editable in the UI."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = tmp_path / "cat" / "p1"
        (house / "steps").mkdir(parents=True)
        (house / "steps" / "01.py").write_text(
            "from build123d import *\n"
            'params = {"length": 40, "width": 20}\n'
            'result = Box(params["length"], params["width"], 8)\n'
        )
        (house / "manifest.json").write_text(
            json.dumps(
                {
                    "id": "p1",
                    "name": "Plate",
                    "steps": [{"index": 1, "instruction": "s1", "code": "steps/01.py"}],
                }
            )
        )
        pid = await load_house(s, led, house)
        versions = await s.list_versions(pid)
        assert versions[-1].parameters == {"length": 40, "width": 20}

    run(go())


def test_load_no_params_block_yields_empty_params(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)  # code is "result = 1"
        pid = await load_house(s, led, house)
        versions = await s.list_versions(pid)
        assert versions[-1].parameters == {}

    run(go())


def test_load_replays_stored_transcript(tmp_path):
    """A step with a transcript replays the real user/assistant turns verbatim."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = tmp_path / "cat" / "t1"
        (house / "steps").mkdir(parents=True)
        (house / "steps" / "01.py").write_text("result = 1\n")
        (house / "manifest.json").write_text(
            json.dumps(
                {
                    "id": "t1",
                    "name": "T",
                    "steps": [
                        {
                            "index": 1,
                            "instruction": "do step 1",
                            "code": "steps/01.py",
                            "transcript": {
                                "user_prompt": "Make a 10mm cube.",
                                "assistant_message": "Here's your 10mm cube.",
                            },
                        }
                    ],
                }
            )
        )
        pid = await load_house(s, led, house)
        session = await s.get_or_create_session(pid)
        msgs = await s.list_messages(session.id)
        assert (msgs[0].role, msgs[0].content) == ("user", "Make a 10mm cube.")
        assert (msgs[1].role, msgs[1].content) == ("assistant", "Here's your 10mm cube.")

    run(go())


def test_load_falls_back_to_placeholder_without_transcript(tmp_path):
    """Legacy steps (no transcript) keep the instruction + placeholder reply."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        pid = await load_house(s, led, house)
        session = await s.get_or_create_session(pid)
        msgs = await s.list_messages(session.id)
        assert (msgs[0].role, msgs[0].content) == ("user", "do step 1")
        assert msgs[1].role == "assistant" and "do step 1" in msgs[1].content

    run(go())


def test_list_state(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        cat = tmp_path / "cat"
        _write_house(cat, "h1", 1)
        _write_house(cat, "h2", 1)
        pid = await load_house(s, led, cat / "h1")
        rows = await list_state(s, cat)
        assert {r["id"]: r["loaded"] for r in rows} == {"h1": True, "h2": False}
        assert {r["id"]: r["project_id"] for r in rows} == {"h1": pid, "h2": None}

    run(go())


def test_list_state_creates_no_database(tmp_path):
    """`list` only reports, so it must not leave a store where there was none.

    Nothing is loaded until something loads it, which makes "no database" and "an
    empty one" the same answer — and the data directory a listing points at is not
    necessarily one it can write.
    """

    async def go():
        s = Store(db_path=tmp_path / "absent" / "db.sqlite", artifacts_dir=tmp_path / "arts")
        cat = tmp_path / "cat"
        _write_house(cat, "h1", 1)

        rows = await list_state(s, cat)

        assert [(r["id"], r["loaded"], r["project_id"]) for r in rows] == [("h1", False, None)]
        assert not (tmp_path / "absent").exists(), "listing created a database"

    run(go())


def test_load_propagates_discovery_metadata_to_ledger(tmp_path):
    """category/tags/description flow from manifest into the ledger (#21)."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = tmp_path / "cat" / "m1"
        (house / "steps").mkdir(parents=True)
        (house / "steps" / "01.py").write_text("result = 1\n")
        (house / "manifest.json").write_text(
            json.dumps(
                {
                    "id": "m1",
                    "name": "Meta House",
                    "category": "bungalow",
                    "tags": ["garage"],
                    "description": "Cosy bungalow.",
                    "steps": [{"index": 1, "instruction": "s1", "code": "steps/01.py"}],
                }
            )
        )
        await load_house(s, led, house)
        entry = led.get("m1")
        assert entry["category"] == "bungalow"
        assert entry["tags"] == ["garage"]
        assert entry["description"] == "Cosy bungalow."
        assert entry["thumbnail"] is False

    run(go())


def test_load_copies_thumbnail_onto_final_version(tmp_path):
    """The baked thumbnail lands beside the final version's artifacts (#21)."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        (house / "artifacts" / "thumbnail.png").write_bytes(b"\x89PNG fake")
        manifest = json.loads((house / "manifest.json").read_text())
        manifest["thumbnail"] = "artifacts/thumbnail.png"
        (house / "manifest.json").write_text(json.dumps(manifest))

        pid = await load_house(s, led, house)
        versions = await s.list_versions(pid)
        art = await s.get_artifact(versions[-1].id, "thumbnail")
        assert art is not None
        assert Path(art.path).read_bytes() == b"\x89PNG fake"
        # earlier versions carry no thumbnail
        assert await s.get_artifact(versions[0].id, "thumbnail") is None
        assert led.get("h1")["thumbnail"] is True

    run(go())


def test_load_missing_thumbnail_file_is_tolerated(tmp_path):
    """A manifest thumbnail whose file is absent loads without one (#21)."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        manifest = json.loads((house / "manifest.json").read_text())
        manifest["thumbnail"] = "artifacts/thumbnail.png"  # never written
        (house / "manifest.json").write_text(json.dumps(manifest))

        pid = await load_house(s, led, house)
        versions = await s.list_versions(pid)
        assert await s.get_artifact(versions[-1].id, "thumbnail") is None
        assert led.get("h1")["thumbnail"] is False

    run(go())


def test_load_surfaces_source_provenance_in_ledger(tmp_path):
    """A source.json beside the manifest lands on the ledger entry (#23)."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        provenance = {
            "dataset": "deepcad",
            "id": "00031420",
            "license": "Onshape public documents",
            "ingested_at": "2026-07-14T00:00:00+00:00",
        }
        (house / "source.json").write_text(json.dumps(provenance))

        await load_house(s, led, house)
        entry = led.get("h1")
        assert entry["source"] == provenance

    run(go())


def test_load_without_source_json_keeps_legacy_shape(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        await load_house(s, led, house)
        assert "source" not in led.get("h1")

    run(go())


def test_load_records_content_hash_and_skips_unchanged(tmp_path):
    """Incremental load (#23): unchanged items are skipped by content hash."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        pid = await load_house(s, led, house)
        entry = led.get("h1")
        assert entry["content_hash"].startswith("sha256:")
        assert await load_house(s, led, house) is None
        assert await s.project_id_for_catalog_item("h1") == pid

    run(go())


def test_load_reloads_when_content_changed(tmp_path):
    """Incremental load (#23): a changed item is reloaded in place."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        pid1 = await load_house(s, led, house)
        (house / "steps" / "01.py").write_text("result = 'changed'\n")

        pid2 = await load_house(s, led, house)
        assert pid2 is not None and pid2 != pid1
        assert len(await s.list_projects()) == 1  # old copy cleared
        assert await s.project_id_for_catalog_item("h1") == pid2

    run(go())


def test_load_legacy_ledger_entry_without_hash_still_skips(tmp_path):
    """Entries recorded before #23 have no content_hash: keep skipping them."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        pid = await load_house(s, led, house)
        entry = led.entries()["h1"]
        del entry["content_hash"]
        led._write({**led.entries(), "h1": entry})

        assert await load_house(s, led, house) is None
        assert await s.project_id_for_catalog_item("h1") == pid

    run(go())


def test_load_reloads_when_provenance_changed(tmp_path):
    """source.json is part of the content hash: provenance edits refresh (#23)."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        (house / "source.json").write_text(json.dumps({"license": "old"}))
        pid1 = await load_house(s, led, house)
        (house / "source.json").write_text(json.dumps({"license": "corrected"}))

        pid2 = await load_house(s, led, house)
        assert pid2 is not None and pid2 != pid1
        assert led.get("h1")["source"] == {"license": "corrected"}

    run(go())


def test_load_house_keeps_file_io_off_the_event_loop(tmp_path, monkeypatch):
    """A load must leave no file read or write on the loop's own thread.

    The api service is answering other requests while an import runs — the
    worker's among them — and every one of those waits behind whatever the loop
    is doing inline. A manifest, every step's source, the hash over all of them,
    each artifact copy and the ledger write are far more filesystem work than
    belongs there, so they go to a worker thread. ``Path.exists`` is deliberately
    not watched: a single stat costs nothing to leave behind, and watching it
    would catch unrelated library calls that happen to run during the load.
    """
    on_loop: list[str] = []
    loop_thread = threading.get_ident()

    def watch(owner, name):
        real = getattr(owner, name)

        def spy(*args, **kwargs):
            if threading.get_ident() == loop_thread:
                on_loop.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, spy)

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        (house / "source.json").write_text(json.dumps({"license": "L"}))
        # Watch only from here: building the fixture above is the test's own I/O.
        for name in ("read_text", "read_bytes", "write_text"):
            watch(Path, name)
        watch(shutil, "copyfile")

        assert await load_house(s, led, house) is not None
        # A reload goes back through clear_house, whose ledger read and write
        # moved off the loop in the same change and would otherwise go unwatched.
        assert await load_house(s, led, house, reload=True) is not None

    run(go())
    assert on_loop == []


def test_a_missing_artifact_leaves_no_version_directory(tmp_path):
    """A source that is not there must not leave an empty artifact directory.

    The existence check is what guards the directory creation, and both travel
    to the worker thread together. Hoisting the one above the other would slip
    past every other test here, because they all write the artifacts they name.
    """

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        manifest = json.loads((house / "manifest.json").read_text())
        manifest["steps"][0]["artifacts"] = {"step": "artifacts/never-baked/model.step"}
        (house / "manifest.json").write_text(json.dumps(manifest))

        pid = await load_house(s, led, house)
        versions = await s.list_versions(pid)
        assert await s.list_artifacts(versions[0].id) == []
        assert not (tmp_path / "arts" / str(versions[0].id)).exists()

    run(go())


def test_clear_interrupted_before_it_forgets_the_entry_is_rebuilt_next_load(tmp_path):
    """A clear that stops between its two halves must break the recoverable way.

    The project row goes first and the entry second, so stopping in between
    leaves the row gone and the entry stale. Whether an item is loaded is the
    row's answer, so the next start reads that as "not loaded" and builds the
    item again, entry and all. Forgetting the entry first would leave the
    opposite half, which the test below this one shows nothing repairs. This
    pins which half goes first, because both orders clear an item that is not
    interrupted and nothing else here would notice the swap.
    """

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        catalog = tmp_path / "cat"
        house = _write_house(catalog, "h1", 2)
        first = await load_house(s, led, house)

        def boom(*_args, **_kwargs):  # the ledger half is called in a worker thread
            raise RuntimeError("stopped before the entry was forgotten")

        # Scoped to the clear: the load after it must meet a working ledger.
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(led, "remove", boom)
            with pytest.raises(RuntimeError):
                await clear_house(s, led, "h1", holder=SHARED)
            assert await s.project_id_for_catalog_item("h1") is None
            assert led.get("h1") is not None  # the stale half the next load repairs

        loaded = await load_all(s, led, catalog)
        assert loaded["h1"] is not None  # a load that raised would report None here
        again = await s.project_id_for_catalog_item("h1")
        assert again == loaded["h1"] and again != first
        assert len(await s.list_versions(again)) == 2
        assert led.get("h1")["step_count"] == 2

    run(go())


def test_a_row_whose_entry_was_forgotten_is_the_half_nothing_repairs(tmp_path):
    """The asymmetry the clear order turns on, asserted on its own.

    Forgetting the entry while the project row stays is the half that stops
    being repairable. The row answers "already loaded", so a load looks for a
    recorded hash to compare against and finds no entry at all — which it reads
    the way it reads an entry written before hashing existed, and skips. The
    item keeps the name-only listing a missing entry leaves it with, and no
    start changes that. Whoever revisits that skip is changing what the clear
    order is built on, so it is asserted here rather than left implied.
    """

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        catalog = tmp_path / "cat"
        house = _write_house(catalog, "h1", 2)
        pid = await load_house(s, led, house)

        led.remove("h1")  # the half a reversed clear would leave behind

        assert await load_house(s, led, house) is None
        assert await load_all(s, led, catalog) == {"h1": None}
        assert await s.project_id_for_catalog_item("h1") == pid
        assert led.get("h1") is None

    run(go())


def test_clear_interrupted_before_it_deletes_the_project_leaves_the_item_whole(
    tmp_path, monkeypatch
):
    """The other stopping point must cost nothing at all.

    The row is deleted first, so a failure there is a clear that never started:
    the row and its entry are both still there and the item is the one it was.
    Forgetting the entry first would spend that half before the failure, and
    what it left would be the half-state no start repairs.
    """

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 2)
        pid = await load_house(s, led, house)
        entry = led.get("h1")

        async def boom(*_args, **_kwargs):  # this half is awaited, not threaded
            raise RuntimeError("stopped before the project was deleted")

        monkeypatch.setattr(s, "delete_project", boom)
        with pytest.raises(RuntimeError):
            await clear_house(s, led, "h1", holder=SHARED)

        assert await s.project_id_for_catalog_item("h1") == pid
        assert led.get("h1") == entry

    run(go())


def test_a_ledger_another_process_is_holding_does_not_fail_the_load(tmp_path, monkeypatch, caplog):
    """The item still loads; only what the panel shows about it is missing.

    A writer in another process is a wait this one refuses rather than sits out.
    Failing the load instead would leave the item not loaded at all, and a retry
    would be skipped by the db the moment the row existed — so carrying on is
    the better of two imperfect answers, not a free one.

    What it costs is the entry, and it stays gone: `load_house` skips a row that
    says "already loaded" with nothing recorded beside it, so this does not come
    back on the next start. `catalog reload` is what rewrites it. The assertion
    on the empty ledger below is that cost, stated rather than implied.
    """
    monkeypatch.setattr(ledger_module, "LOCK_WAIT", 0.1)
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 1)

    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await load_house(s, led, house)
        return pid, await s.project_id_for_catalog_item("h1")

    with open(led.lock_path, "a") as holder:
        ledger_module.fcntl.flock(holder, ledger_module.fcntl.LOCK_EX)
        with caplog.at_level(logging.WARNING):
            pid, marked = run(go())

    assert pid is not None, "the item must load even with the ledger held"
    assert marked == pid, "and be marked read-only, which is the db's answer"
    assert led.entries() == {}, "the entry is what was given up"
    assert "h1" in caplog.text, caplog.text


def test_a_reload_is_what_brings_a_given_up_entry_back(tmp_path, monkeypatch):
    """The remedy the other tests' comments name, held to actually working.

    An ordinary load will not do it: a row that says "already loaded" with no
    entry beside it is skipped, which is the whole reason a dropped entry is a
    lasting cost rather than a momentary one. `reload` is what goes back through
    `clear_house` and builds the item again, entry and all — so the advice this
    change gives an operator, and the one the startup path already gives after
    an unreadable ledger is moved aside, is checked rather than assumed.
    """
    monkeypatch.setattr(ledger_module, "LOCK_WAIT", 0.1)
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 1)

    async def load(**kwargs):
        s = _store(tmp_path)
        await s.init()
        return await load_house(s, led, house, **kwargs)

    with open(led.lock_path, "a") as holder:
        ledger_module.fcntl.flock(holder, ledger_module.fcntl.LOCK_EX)
        assert run(load()) is not None
    assert led.entries() == {}, "the entry was dropped, which is what needs undoing"

    assert run(load()) is None, "an ordinary load skips it, which is why reload is the advice"

    assert run(load(reload=True)) is not None
    entry = led.get("h1")
    assert entry is not None, "`catalog reload` has to be able to rewrite the entry"
    assert entry["step_count"] == 1 and entry["name"] == "Name h1"


def test_a_clear_still_clears_when_another_process_holds_the_ledger(tmp_path, monkeypatch, caplog):
    """The project row is the half that decides, and it goes first regardless.

    A clear reached from an import holds the import gate, so parking here behind
    a process this one knows nothing about would stop every import on the
    machine. The entry left behind is the same leftover an unreadable ledger
    leaves, and the next load overwrites it — while the item is, by the only
    record that answers for read-only access, gone.
    """
    monkeypatch.setattr(ledger_module, "LOCK_WAIT", 0.1)
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 1)

    async def load():
        s = _store(tmp_path)
        await s.init()
        return s, await load_house(s, led, house)

    store, pid = run(load())
    assert pid is not None and led.get("h1") is not None

    async def clear(s):
        return await clear_house(s, led, "h1", holder=SHARED), await s.project_id_for_catalog_item(
            "h1"
        )

    with open(led.lock_path, "a") as holder:
        ledger_module.fcntl.flock(holder, ledger_module.fcntl.LOCK_EX)
        with caplog.at_level(logging.WARNING):
            cleared, still_marked = run(clear(store))

    assert cleared is True, "the project going is enough to count as cleared"
    assert still_marked is None, "and it did go"
    assert led.get("h1") is not None, "the entry is the half that was left"
    assert "held by another process; left a stale entry" in caplog.text, caplog.text


def test_load_refuses_an_item_whose_code_escapes_the_directory(tmp_path):
    """The loader never reads a file the manifest points at outside the item."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        (tmp_path / "cat" / "outside.py").write_text("result = 'outside'\n")
        manifest = json.loads((house / "manifest.json").read_text())
        manifest["steps"][0]["code"] = "../outside.py"
        (house / "manifest.json").write_text(json.dumps(manifest))

        with pytest.raises(ValueError, match="inside the item directory"):
            await load_house(s, led, house)
        assert await s.list_projects() == []

    run(go())


def test_load_refuses_at_the_read_and_leaves_no_half_built_item(tmp_path, monkeypatch):
    """A file that passed the manifest check can be swapped before the loader reads it.

    Standing in for the swap: a manifest object whose artifact path escapes,
    handed to the loader as if the check had passed. The refusal comes from the
    copy, after the project row exists, and takes that row with it — left
    behind, the item would read as loaded and never be rebuilt.
    """
    from cadless.catalog import loader as loader_module
    from cadless.catalog.manifest import CatalogManifest

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)
        tampered = json.loads((house / "manifest.json").read_text())
        tampered["steps"][0]["artifacts"]["step"] = "../outside.step"
        monkeypatch.setattr(
            loader_module, "load_manifest", lambda _dir: CatalogManifest.model_validate(tampered)
        )

        with pytest.raises(ValueError, match="inside the item directory"):
            await load_house(s, led, house)
        assert await s.list_projects() == []
        assert await s.project_id_for_catalog_item("h1") is None

    run(go())


def test_a_file_swapped_for_a_link_after_the_check_is_refused_at_the_read(tmp_path, monkeypatch):
    """The check is repeated where a file is opened, not only when the manifest is read."""
    outside = tmp_path / "outside.step"
    outside.write_text("not for serving")
    real_add_version = Store.add_version

    async def swap_then_add(self, *args, **kwargs):
        target = tmp_path / "cat" / "h1" / "artifacts" / "01" / "model.step"
        target.unlink()
        target.symlink_to(outside)
        return await real_add_version(self, *args, **kwargs)

    monkeypatch.setattr(Store, "add_version", swap_then_add)

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        house = _write_house(tmp_path / "cat", "h1", 1)

        with pytest.raises(ValueError, match="inside the item directory"):
            await load_house(s, led, house)
        assert await s.list_projects() == []
        assert not list((tmp_path / "arts").rglob("model.step"))

    run(go())


def _write_parts_item(catalog_dir: Path, house_id: str, files: dict[str, bytes | None]) -> Path:
    """One step whose artifacts are ``files``, listed in the manifest in this order.

    Each key is written as the manifest spells it; a value of ``None`` names a
    file the item does not have.
    """
    house = catalog_dir / house_id
    (house / "steps").mkdir(parents=True, exist_ok=True)
    (house / "steps" / "01.py").write_text("result = 1\n")
    (house / "artifacts").mkdir(exist_ok=True)
    artifacts = {}
    for n, (key, content) in enumerate(files.items()):
        rel = f"artifacts/{n}.bin"
        if content is not None:
            (house / rel).write_bytes(content)
        artifacts[key] = rel
    step = {"index": 1, "instruction": "parts", "code": "steps/01.py", "artifacts": artifacts}
    (house / "manifest.json").write_text(
        json.dumps({"id": house_id, "name": house_id, "steps": [step]})
    )
    return house


def _loaded_parts(tmp_path: Path, house: Path) -> list[tuple[str, int, str, bytes]]:
    """(kind, part, file name, bytes) of every artifact the loaded item's step holds."""

    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await load_house(s, Ledger(tmp_path / "ledger.json"), house)
        (version,) = await s.list_versions(pid)
        return sorted(
            (a.kind, a.part, Path(a.path).name, Path(a.path).read_bytes())
            for a in await s.list_artifacts(version.id)
        )

    return run(go())


def test_the_loader_declares_the_part_key_separator_it_reads():
    """A reader of baked items asks the loader how it spells a later part's key.

    Nothing in the engine reads the name back, so without this a cleanup could
    drop it and only that reader would notice — by no longer finding the loader
    able to read part keys at all.
    """
    from cadless.catalog import loader as loader_module

    assert loader_module.PART_KEY_SEPARATOR == ":"


def test_a_later_part_loads_under_its_kind_and_number(tmp_path):
    """`glb:1` is the second glb part, as a live build stores it, not a kind of its own.

    Stored as kind `glb:1`, it is a kind the viewer never asks for, and the
    part it does ask for is not there — so the item shows one part of several.
    """
    house = _write_parts_item(
        tmp_path / "cat",
        "parts",
        {"glb": b"glb-0", "glb:1": b"glb-1", "stl": b"stl-0", "stl:1": b"stl-1"},
    )

    assert _loaded_parts(tmp_path, house) == [
        ("glb", 0, "model_p0.glb", b"glb-0"),
        ("glb", 1, "model_p1.glb", b"glb-1"),
        ("stl", 0, "model_p0.stl", b"stl-0"),
        ("stl", 1, "model_p1.stl", b"stl-1"),
    ]


def test_parts_are_numbered_by_their_key_not_by_where_the_manifest_lists_them(tmp_path):
    """The store numbers a kind's files in the order they are added.

    So the order the manifest happens to list its keys in must not decide which
    file becomes which part.
    """
    house = _write_parts_item(
        tmp_path / "cat", "parts", {"glb:2": b"glb-2", "glb": b"glb-0", "glb:1": b"glb-1"}
    )

    assert _loaded_parts(tmp_path, house) == [
        ("glb", 0, "model_p0.glb", b"glb-0"),
        ("glb", 1, "model_p1.glb", b"glb-1"),
        ("glb", 2, "model_p2.glb", b"glb-2"),
    ]


def test_part_numbers_are_ordered_as_numbers_not_as_text(tmp_path):
    """Read as text, `glb:10` sorts before `glb:2` and would be filed as part 2."""
    keys = ["glb"] + [f"glb:{n}" for n in range(1, 11)]
    listed = sorted(keys)  # text order: glb, glb:1, glb:10, glb:2, ...
    house = _write_parts_item(tmp_path / "cat", "kit", {key: key.encode() for key in listed})

    loaded = _loaded_parts(tmp_path, house)

    assert [(part, content) for _, part, _, content in loaded] == [
        (n, key.encode()) for n, key in enumerate(keys)
    ]


def test_a_later_part_swapped_for_a_link_while_an_earlier_one_copies_is_refused(
    tmp_path, monkeypatch
):
    """Each part's path is checked as that part is opened.

    Checking every part before the first copy would leave the later ones
    unchecked for as long as the earlier ones take, and a link put in that time
    would be copied and served as a part of the item.
    """
    from cadless.catalog import loader as loader_module

    outside = tmp_path / "outside.glb"
    outside.write_bytes(b"not for serving")
    house = _write_parts_item(tmp_path / "cat", "parts", {"glb": b"glb-0", "glb:1": b"glb-1"})
    real_copy = loader_module._copy_artifact

    def copy_then_swap_the_next_part(store, version_id, src, filename):
        dst = real_copy(store, version_id, src, filename)
        if filename == "model_p0.glb":
            later = house / "artifacts" / "1.bin"
            later.unlink()
            later.symlink_to(outside)
        return dst

    monkeypatch.setattr(loader_module, "_copy_artifact", copy_then_swap_the_next_part)

    async def go():
        s = _store(tmp_path)
        await s.init()
        with pytest.raises(ValueError, match="inside the item directory"):
            await load_house(s, Ledger(tmp_path / "ledger.json"), house)
        assert await s.list_projects() == []

    run(go())
    stored = [p for p in (tmp_path / "arts").rglob("*") if p.is_file()]
    assert not [p for p in stored if p.read_bytes() == b"not for serving"]


def test_a_kind_missing_one_of_its_part_files_is_left_out_whole(tmp_path):
    """Artifacts may be missing, but part of a kind may not stand in for all of it.

    Registering the parts that are there would number every part after the gap
    one lower than the manifest said, and the viewer would draw them out of place.
    Nothing of the kind is copied either, so no file sits in the version's
    directory that no row accounts for.
    """
    house = _write_parts_item(
        tmp_path / "cat",
        "parts",
        {
            "glb": b"glb-0",
            "glb:1": None,
            "glb:2": b"glb-2",
            "stl": b"stl-0",
            "stl:1": b"stl-1",
            "stl:2": b"stl-2",
        },
    )

    assert _loaded_parts(tmp_path, house) == [
        ("stl", 0, "model_p0.stl", b"stl-0"),
        ("stl", 1, "model_p1.stl", b"stl-1"),
        ("stl", 2, "model_p2.stl", b"stl-2"),
    ]
    assert not list((tmp_path / "arts").rglob("*.glb"))


def test_a_kind_with_one_part_keeps_the_plain_file_name(tmp_path):
    """A single-part kind is written exactly as before parts had numbers."""
    house = _write_parts_item(tmp_path / "cat", "single", {"glb": b"glb-0", "step": b"step-0"})

    assert _loaded_parts(tmp_path, house) == [
        ("glb", 0, "model.glb", b"glb-0"),
        ("step", 0, "model.step", b"step-0"),
    ]


# --- part names and whole-assembly files ------------------------------------


def _write_assembly_item(catalog_dir: Path, house_id: str, *, new: bool) -> Path:
    """One step of two parts; ``new`` adds part names and the whole-assembly files."""
    house = catalog_dir / house_id
    (house / "steps").mkdir(parents=True, exist_ok=True)
    (house / "steps" / "01.py").write_text("result = 1\n")
    art = house / "artifacts" / "01"
    art.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for n in range(2):
        (art / f"model_p{n}.stl").write_bytes(bytes([n]) * 84)
        (art / f"model_p{n}.glb").write_bytes(b"glTF" + bytes([n]))
        artifacts["stl" if n == 0 else f"stl:{n}"] = f"artifacts/01/model_p{n}.stl"
        artifacts["glb" if n == 0 else f"glb:{n}"] = f"artifacts/01/model_p{n}.glb"
    step = {"index": 1, "instruction": "build it", "code": "steps/01.py", "artifacts": artifacts}
    if new:
        (art / "assembly.glb").write_bytes(b"glTF-whole")
        (art / "assembly.step").write_text("ISO-10303-21; whole")
        step["artifacts"] = {
            **artifacts,
            "assembly_glb": "artifacts/01/assembly.glb",
            "assembly_step": "artifacts/01/assembly.step",
        }
        step["parts"] = ["base", "lid"]
    (house / "manifest.json").write_text(
        json.dumps({"id": house_id, "name": house_id, "steps": [step]})
    )
    return house


def _loaded(tmp_path, house):
    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await load_house(s, Ledger(tmp_path / f"ledger-{house.name}.json"), house)
        version = (await s.list_versions(pid))[-1]
        return version, await s.list_artifacts(version.id)

    return run(go())


def test_a_legacy_item_and_a_new_one_file_the_same_part_files(tmp_path):
    _, legacy = _loaded(tmp_path, _write_assembly_item(tmp_path / "cat", "old", new=False))
    _, new = _loaded(tmp_path, _write_assembly_item(tmp_path / "cat", "new", new=True))

    def model_rows(rows):
        return sorted((a.kind, a.part, Path(a.path).name) for a in rows if a.kind in ("stl", "glb"))

    assert model_rows(new) == model_rows(legacy)


def test_a_new_item_files_its_whole_assembly_under_its_own_names(tmp_path):
    _, rows = _loaded(tmp_path, _write_assembly_item(tmp_path / "cat", "new", new=True))
    whole = {a.kind: (a.part, Path(a.path).name) for a in rows if a.kind.startswith("assembly")}
    assert whole == {"assembly_glb": (0, "assembly.glb"), "assembly_step": (0, "assembly.step")}


def test_a_new_item_keeps_its_part_names_on_the_version(tmp_path):
    version, _ = _loaded(tmp_path, _write_assembly_item(tmp_path / "cat", "new", new=True))
    assert [p["name"] for p in version.parts] == ["base", "lid"]


_AT = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _write_kept_item(catalog_dir: Path, house_id: str, *, named: bool = True) -> Path:
    """One step kept in solids: a body and two wheels placing one solid."""
    house = catalog_dir / house_id
    (house / "steps").mkdir(parents=True, exist_ok=True)
    (house / "steps" / "01.py").write_text("result = 1\n")
    art = house / "artifacts" / "01"
    art.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for n in range(2):
        (art / f"kept{n}.glb").write_bytes(b"glTF" + bytes([n]))
        (art / f"kept{n}.step").write_text(f"ISO-10303-21; {n}")
        artifacts["solid_glb" if n == 0 else f"solid_glb:{n}"] = f"artifacts/01/kept{n}.glb"
        artifacts["solid_step" if n == 0 else f"solid_step:{n}"] = f"artifacts/01/kept{n}.step"
    placements = [
        {"solid": 0, "location": _AT},
        {"solid": 1, "location": [*_AT[:3], -5.0, *_AT[4:]]},
        {"solid": 1, "location": [*_AT[:3], 5.0, *_AT[4:]]},
    ]
    step = {
        "index": 1,
        "instruction": "build it",
        "code": "steps/01.py",
        "artifacts": artifacts,
        "placements": placements,
    }
    if named:
        step["parts"] = ["body", "left", "right"]
    (house / "manifest.json").write_text(
        json.dumps({"id": house_id, "name": house_id, "steps": [step]})
    )
    return house


def test_an_item_kept_in_solids_files_each_solid_under_the_name_a_build_gives_it(tmp_path):
    _, rows = _loaded(tmp_path, _write_kept_item(tmp_path / "cat", "kept"))
    kept = sorted((a.kind, a.part, Path(a.path).name) for a in rows)
    assert kept == [
        ("solid_glb", 0, "solid_0.glb"),
        ("solid_glb", 1, "solid_1.glb"),
        ("solid_step", 0, "solid_0.step"),
        ("solid_step", 1, "solid_1.step"),
    ]


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_an_item_kept_in_solids_keeps_where_each_part_places_which_solid(tmp_path, named):
    version, _ = _loaded(tmp_path, _write_kept_item(tmp_path / "cat", "kept", named=named))
    assert [(p["solid"], p["location"][3]) for p in version.parts] == [
        (0, 0.0),
        (1, -5.0),
        (1, 5.0),
    ]
    names = ["body", "left", "right"] if named else ["part0", "part1", "part2"]
    assert [p["name"] for p in version.parts] == names


def test_a_legacy_item_records_no_part_names(tmp_path):
    version, _ = _loaded(tmp_path, _write_assembly_item(tmp_path / "cat", "old", new=False))
    assert version.parts is None


# --- the motion a step carries ------------------------------------------------

# A motion for a step of two parts: a base that stays and a lid lifted off it.
_LID_MOTION = json.dumps(
    {"order": [0, 1], "releases": [[], [0, 0, 1]], "stretch": [1, 1], "explode_fraction": 0.35}
).encode()


def _write_motion_item(
    catalog_dir: Path,
    house_id: str,
    motion: bytes | None,
    keys: tuple[str, ...] = ("assembly",),
    glbs: int = 2,
) -> Path:
    """One step of ``glbs`` glb parts listing ``motion`` under each of ``keys``.

    The motion sits in the item under a name of the author's choosing; ``None``
    lists one the item does not have.
    """
    house = catalog_dir / house_id
    (house / "steps").mkdir(parents=True, exist_ok=True)
    (house / "steps" / "01.py").write_text("result = 1\n")
    art = house / "artifacts" / "01"
    art.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for n in range(glbs):
        (art / f"model_p{n}.glb").write_bytes(b"glTF" + bytes([n]))
        artifacts["glb" if n == 0 else f"glb:{n}"] = f"artifacts/01/model_p{n}.glb"
    if motion is not None:
        (art / "motion.json").write_bytes(motion)
    for key in keys:
        artifacts[key] = "artifacts/01/motion.json"
    step = {"index": 1, "instruction": "build it", "code": "steps/01.py", "artifacts": artifacts}
    (house / "manifest.json").write_text(
        json.dumps({"id": house_id, "name": house_id, "steps": [step]})
    )
    return house


def test_a_step_s_motion_is_filed_under_the_name_a_build_gives_its_own(tmp_path):
    """The viewer asks a version for its motion by kind, and a version built
    here keeps it as `assembly.json`; a loaded item's reads back the same."""
    _, rows = _loaded(tmp_path, _write_motion_item(tmp_path / "cat", "kit", _LID_MOTION))
    motions = [
        (a.part, Path(a.path).name, Path(a.path).read_bytes()) for a in rows if a.kind == "assembly"
    ]
    assert motions == [(0, "assembly.json", _LID_MOTION)]


def test_a_motion_the_viewer_would_not_play_is_refused_with_its_step(tmp_path):
    from cadless.catalog.manifest import load_manifest

    for_three = json.dumps({**json.loads(_LID_MOTION), "order": [0, 1, 2]}).encode()
    house = _write_motion_item(tmp_path / "cat", "kit", for_three)

    with pytest.raises(ValueError, match="step 1.*order lists 3 parts, but 2 are drawn"):
        load_manifest(house)


def test_a_listed_motion_that_is_not_there_is_left_alone(tmp_path):
    """Missing, as any other artifact may be; the version simply has none."""
    from cadless.catalog.manifest import load_manifest

    house = _write_motion_item(tmp_path / "cat", "kit", None)

    assert load_manifest(house).steps[0].artifacts["assembly"] == "artifacts/01/motion.json"


def test_a_motion_too_large_to_be_one_is_refused_without_being_read(tmp_path, monkeypatch):
    from cadless.assembly_motion import MAX_MOTION_BYTES
    from cadless.catalog.manifest import load_manifest

    house = _write_motion_item(tmp_path / "cat", "kit", _LID_MOTION.ljust(MAX_MOTION_BYTES + 1))
    real_open = Path.open

    def open_anything_but_the_motion(self, *args, **kwargs):
        assert self.name != "motion.json", "the motion was opened"
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_anything_but_the_motion)

    with pytest.raises(ValueError, match="step 1.*more than the"):
        load_manifest(house)


def test_a_motion_on_a_step_of_one_part_is_refused(tmp_path):
    """A step of one glb file is drawn whole, with no part to move, so no motion
    plays on it -- not even one naming that one part."""
    from cadless.catalog.manifest import load_manifest

    one = json.dumps(
        {"order": [0], "releases": [[0, 0, 1]], "stretch": [1], "explode_fraction": 0.35}
    ).encode()
    house = _write_motion_item(tmp_path / "cat", "kit", one, glbs=1)

    with pytest.raises(ValueError, match="step 1.*order lists 1 parts, but 0 are drawn"):
        load_manifest(house)


def test_a_motion_several_steps_share_is_read_once(tmp_path, monkeypatch):
    """Judged once per number of parts a step draws, so a manifest repeating a
    path does not repeat the reading of the file behind it."""
    import cadless.assembly_motion as motion_module
    from cadless.catalog.manifest import load_manifest

    house = _write_motion_item(tmp_path / "cat", "kit", _LID_MOTION)
    written = json.loads((house / "manifest.json").read_text())
    step = written["steps"][0]
    for index in (2, 3, 4):
        (house / "steps" / f"0{index}.py").write_text("result = 1\n")
        written["steps"].append({**step, "index": index, "code": f"steps/0{index}.py"})
    (house / "manifest.json").write_text(json.dumps(written))
    reads = []
    real_parse = motion_module.parse_motion

    def counted(raw):
        reads.append(len(raw))
        return real_parse(raw)

    monkeypatch.setattr(motion_module, "parse_motion", counted)

    load_manifest(house)

    assert reads == [len(_LID_MOTION)]


def test_a_shared_motion_is_judged_again_for_a_step_drawing_another_count(tmp_path):
    """Passed for two parts, the same file is still no motion of three."""
    from cadless.catalog.manifest import load_manifest

    house = _write_motion_item(tmp_path / "cat", "kit", _LID_MOTION)
    written = json.loads((house / "manifest.json").read_text())
    step = written["steps"][0]
    (house / "steps" / "02.py").write_text("result = 1\n")
    (house / "artifacts" / "01" / "model_p2.glb").write_bytes(b"glTF" + bytes([2]))
    artifacts = {**step["artifacts"], "glb:2": "artifacts/01/model_p2.glb"}
    written["steps"].append({**step, "index": 2, "code": "steps/02.py", "artifacts": artifacts})
    (house / "manifest.json").write_text(json.dumps(written))

    with pytest.raises(ValueError, match="step 2.*order lists 2 parts, but 3 are drawn"):
        load_manifest(house)


def test_a_motion_judged_is_let_go_before_the_next_is_read(tmp_path, monkeypatch):
    """Only a verdict is kept per file: an item of many motions never holds more
    than one of them read at once."""
    import gc
    import weakref

    import cadless.assembly_motion as motion_module
    from cadless.catalog.manifest import load_manifest

    house = _write_motion_item(tmp_path / "cat", "kit", _LID_MOTION)
    written = json.loads((house / "manifest.json").read_text())
    step = written["steps"][0]
    for index in (2, 3):
        (house / "steps" / f"0{index}.py").write_text("result = 1\n")
        (house / "artifacts" / "01" / f"motion{index}.json").write_bytes(_LID_MOTION)
        artifacts = {**step["artifacts"], "assembly": f"artifacts/01/motion{index}.json"}
        written["steps"].append(
            {**step, "index": index, "code": f"steps/0{index}.py", "artifacts": artifacts}
        )
    (house / "manifest.json").write_text(json.dumps(written))

    class Held(dict):
        pass

    earlier = []
    real_parse = motion_module.parse_motion

    def parse(raw):
        gc.collect()
        assert all(ref() is None for ref in earlier), "a motion judged earlier is still held"
        payload = Held(real_parse(raw))
        earlier.append(weakref.ref(payload))
        return payload

    monkeypatch.setattr(motion_module, "parse_motion", parse)

    load_manifest(house)

    assert len(earlier) == 3


def test_a_motion_keyed_twice_on_one_step_is_refused(tmp_path):
    """One file for the whole build: a second key would file a second copy of it."""
    from cadless.catalog.manifest import load_manifest

    house = _write_motion_item(
        tmp_path / "cat", "kit", _LID_MOTION, keys=("assembly", "assembly:1")
    )

    with pytest.raises(ValueError, match="keyed once"):
        load_manifest(house)


def _write_measured_item(catalog_dir: Path, item_id: str, domain: str, bbox, volume) -> Path:
    """A one-step item whose step records its size and volume as the bake does: in
    the units the item's domain is authored in."""
    item = catalog_dir / item_id
    (item / "steps").mkdir(parents=True, exist_ok=True)
    (item / "steps" / "01.py").write_text("result = 1\n")
    step = {
        "index": 1,
        "instruction": "do step 1",
        "code": "steps/01.py",
        "artifacts": {},
        "geometry": {"volume": volume, "bbox": bbox},
    }
    manifest = {"id": item_id, "name": item_id, "domain": domain, "steps": [step]}
    (item / "manifest.json").write_text(json.dumps(manifest))
    return item


def _recorded(tmp_path: Path, item: Path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await load_house(s, Ledger(tmp_path / "ledger.json"), item)
        version = (await s.list_versions(pid))[-1]
        return version.bbox, version.volume

    return run(go())


def test_an_item_authored_in_metres_records_its_size_and_volume_in_millimetres(tmp_path):
    item = _write_measured_item(tmp_path / "cat", "house1", "house", [12.4, 8.4, 6.9], 158.0)

    bbox, volume = _recorded(tmp_path, item)

    assert bbox == pytest.approx((12400.0, 8400.0, 6900.0))
    assert volume == pytest.approx(158.0e9)


def test_an_item_authored_in_millimetres_records_its_size_and_volume_as_they_are(tmp_path):
    item = _write_measured_item(tmp_path / "cat", "part1", "mechanical", [60.0, 40.0, 40.0], 9.5e4)

    bbox, volume = _recorded(tmp_path, item)

    assert bbox == pytest.approx((60.0, 40.0, 40.0))
    assert volume == pytest.approx(9.5e4)


def _hash_recorded_before_millimetres(item: Path) -> str:
    """What an engine that copied the recorded geometry as it was wrote in the ledger
    for a one-step item with no source file."""
    import hashlib

    digest = hashlib.sha256()
    digest.update((item / "manifest.json").read_bytes())
    digest.update((item / "steps" / "01.py").read_bytes())
    return "sha256:" + digest.hexdigest()


def _loaded_by_an_earlier_engine(tmp_path: Path, item: Path, monkeypatch):
    """The item filed as an engine that copied its recorded sizes as they were filed
    it, then loaded twice by this one. Returns the project and the last version's
    ``(bbox, volume)`` before the two loads, their answers, and the same after
    them with the hash the ledger then records."""
    from cadless.catalog import loader

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")

        async def state():
            pid = await s.project_id_for_catalog_item(item.name)
            version = (await s.list_versions(pid))[-1]
            return pid, (version.bbox, version.volume)

        with monkeypatch.context() as earlier:
            earlier.setattr(loader, "_mm_per_unit", lambda manifest: 1.0)
            await load_house(s, led, item)
        assert led.get(item.name)["content_hash"] == _hash_recorded_before_millimetres(item)
        before = await state()
        answers = [await load_house(s, led, item), await load_house(s, led, item)]
        return before, answers, (*await state(), led.get(item.name)["content_hash"])

    return run(go())


def test_an_item_in_metres_filed_before_its_sizes_were_converted_is_converted_where_it_is(
    tmp_path, monkeypatch
):
    item = _write_measured_item(tmp_path / "cat", "house1", "house", [12.4, 8.4, 6.9], 158.0)

    from cadless.catalog.loader import item_content_hash

    (pid_before, filed_before), answers, after = _loaded_by_an_earlier_engine(
        tmp_path, item, monkeypatch
    )
    pid_after, filed_after, recorded = after

    assert filed_before[0] == pytest.approx((12.4, 8.4, 6.9))
    assert answers == [None, None]  # neither load made a new project
    assert pid_after == pid_before  # so every copy still names its source
    assert filed_after[0] == pytest.approx((12400.0, 8400.0, 6900.0))  # converted once
    assert filed_after[1] == pytest.approx(158.0e9)
    assert recorded == item_content_hash(item)  # so the next start does not look again


def test_an_item_in_millimetres_loaded_by_an_earlier_engine_is_left_as_it_is(tmp_path, monkeypatch):
    item = _write_measured_item(tmp_path / "cat", "part1", "mechanical", [60.0, 40.0, 40.0], 9.5e4)

    (pid_before, filed_before), answers, (pid_after, filed_after, _) = _loaded_by_an_earlier_engine(
        tmp_path, item, monkeypatch
    )

    assert answers == [None, None]
    assert (pid_after, filed_after) == (pid_before, filed_before)


def _filed_unconverted(s, led, item, monkeypatch):
    """File ``item`` as an engine that copied its recorded sizes as they were did."""
    from cadless.catalog import loader

    async def go():
        with monkeypatch.context() as earlier:
            earlier.setattr(loader, "_mm_per_unit", lambda manifest: 1.0)
            await load_house(s, led, item)

    return go()


def test_converting_an_item_in_place_changes_nothing_else_its_entry_says(tmp_path, monkeypatch):
    from cadless.catalog.loader import item_content_hash

    item = _write_measured_item(tmp_path / "cat", "house1", "house", [12.4, 8.4, 6.9], 158.0)

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        await _filed_unconverted(s, led, item, monkeypatch)
        before = led.get(item.name)
        await load_house(s, led, item)
        return before, led.get(item.name)

    before, after = run(go())

    assert after == {**before, "content_hash": item_content_hash(item)}


def test_an_item_whose_sizes_could_not_be_set_keeps_the_hash_that_says_so(tmp_path, monkeypatch):
    item = _write_measured_item(tmp_path / "cat", "house1", "house", [12.4, 8.4, 6.9], 158.0)

    async def refuse(self, project_id, geometry):
        raise RuntimeError("the store went away")

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        await _filed_unconverted(s, led, item, monkeypatch)
        before = led.get(item.name)["content_hash"]
        monkeypatch.setattr(Store, "set_catalog_geometry", refuse)
        with pytest.raises(RuntimeError):
            await load_house(s, led, item)
        return before, led.get(item.name)["content_hash"]

    before, after = run(go())

    assert after == before  # so the next load converts it


@pytest.mark.parametrize(
    "refusal",
    [
        pytest.param(lambda: LedgerBusy("held"), id="busy"),
        pytest.param(lambda: OSError(28, "No space left on device"), id="unwritable"),
    ],
)
def test_a_ledger_that_cannot_record_the_conversion_does_not_fail_the_load(
    tmp_path, monkeypatch, refusal
):
    """A ledger that is held, or that nothing can write, must not fail the load:
    the sizes are set, and the next load records them."""
    item = _write_measured_item(tmp_path / "cat", "house1", "house", [12.4, 8.4, 6.9], 158.0)

    def refused(self, house_id, content_hash):
        raise refusal()

    async def go():
        s = _store(tmp_path)
        await s.init()
        led = Ledger(tmp_path / "ledger.json")
        await _filed_unconverted(s, led, item, monkeypatch)
        monkeypatch.setattr(Ledger, "set_content_hash", refused)
        answer = await load_house(s, led, item)
        pid = await s.project_id_for_catalog_item(item.name)
        return answer, (await s.list_versions(pid))[-1].bbox

    answer, bbox = run(go())

    assert answer is None
    assert bbox == pytest.approx((12400.0, 8400.0, 6900.0))  # converted; recorded next time


def test_catalogue_sizes_are_set_only_on_a_catalogue_project_with_a_version_for_each(tmp_path):
    async def go():
        s = _store(tmp_path)
        await s.init()
        own = await s.create_project("mine")
        await s.add_version(own.id, "p", "result = 1\n", ok=True, volume=1.0, bbox=(1, 1, 1))
        with pytest.raises(ValueError):
            await s.set_catalog_geometry(own.id, [(2.0, (2, 2, 2))])
        item = _write_measured_item(tmp_path / "cat", "house1", "house", [12.4, 8.4, 6.9], 158.0)
        pid = await load_house(s, Ledger(tmp_path / "ledger.json"), item)
        with pytest.raises(ValueError):
            await s.set_catalog_geometry(pid, [(1.0, (1, 1, 1)), (2.0, (2, 2, 2))])
        return (await s.list_versions(own.id))[0].bbox, (await s.list_versions(pid))[0].bbox

    own_bbox, item_bbox = run(go())

    assert own_bbox == pytest.approx((1, 1, 1))
    assert item_bbox == pytest.approx((12400.0, 8400.0, 6900.0))


def test_a_step_a_version_cannot_record_is_refused_before_the_row_is_made(tmp_path):
    """``params`` holding a set is a literal the params block reads and one a
    version's record cannot be written with. Passed, it failed the load after the
    row was made, naming nothing; no check a load from a directory runs reads the
    code, so the loader reads this itself."""
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 2)
    (house / "steps" / "01.py").write_text("params = {'holes': {1, 2}}\nresult = 1\n")

    async def go():
        s = _store(tmp_path)
        await s.init()
        with pytest.raises(
            ValueError, match=r"^h1: steps/01\.py: `params` entry 'holes' holds a set"
        ):
            await load_house(s, led, house)
        left = await s.project_id_for_catalog_item("h1"), await s.list_projects()
        (house / "steps" / "01.py").write_text("result = 1\n")
        pid = await load_house(s, led, house)
        return left, pid, await s.list_versions(pid) if pid else []

    (row, projects), pid, versions = run(go())

    assert (row, projects) == (None, [])
    assert pid is not None and len(versions) == 2
    assert led.get("h1") is not None


def test_a_changed_item_whose_step_cannot_be_recorded_leaves_the_loaded_copy(tmp_path):
    """Refused before the loaded copy is cleared for its replacement, which would
    otherwise leave the item with neither."""
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 2)

    async def go():
        s = _store(tmp_path)
        await s.init()
        loaded = await load_house(s, led, house)
        (house / "steps" / "02.py").write_text("params = {'holes': {1, 2}}\nresult = 2\n")
        with pytest.raises(ValueError, match="holds a set"):
            await load_house(s, led, house)
        return loaded, await s.project_id_for_catalog_item("h1"), await s.list_versions(loaded)

    loaded, after, versions = run(go())

    assert loaded is not None and after == loaded
    assert len(versions) == 2


@pytest.mark.parametrize(
    "call", ["add_version", "add_artifact", "add_message", "set_current_version"]
)
def test_a_store_write_that_fails_part_way_takes_the_row_back_out(tmp_path, monkeypatch, call):
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 2)

    async def go():
        s = _store(tmp_path)
        await s.init()

        async def refused(*_args, **_kwargs):
            raise RuntimeError(f"{call} refused")

        monkeypatch.setattr(s, call, refused)
        with pytest.raises(RuntimeError):
            await load_house(s, led, house)
        return await s.project_id_for_catalog_item("h1"), await s.list_projects()

    assert run(go()) == (None, [])
    assert [p for p in (tmp_path / "arts").rglob("*") if p.is_file()] == []


def test_a_ledger_that_cannot_be_written_leaves_the_item_loaded(tmp_path, monkeypatch):
    """As a ledger that cannot be read does: a lock file another user made, or a
    full disk, fails every write, and undoing the load each time would leave the
    catalog empty on every start."""
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 1)

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(led, "record", full)

    async def go():
        s = _store(tmp_path)
        await s.init()
        pid = await load_house(s, led, house)
        return pid, await s.project_id_for_catalog_item("h1"), await s.list_versions(pid)

    pid, marked, versions = run(go())

    assert pid is not None and marked == pid and len(versions) == 1


def test_a_cancelled_load_takes_the_row_back_out(tmp_path, monkeypatch):
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 2)

    async def go():
        s = _store(tmp_path)
        await s.init()
        reached = asyncio.Event()

        async def waits(*_args, **_kwargs):
            reached.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(s, "add_message", waits)
        load = asyncio.create_task(load_house(s, led, house))
        await reached.wait()
        load.cancel()
        with pytest.raises(asyncio.CancelledError):
            await load
        return await s.project_id_for_catalog_item("h1"), await s.list_projects()

    assert run(go()) == (None, [])


def test_a_clear_that_fails_too_does_not_hide_what_stopped_the_load(tmp_path, monkeypatch, caplog):
    led = Ledger(tmp_path / "ledger.json")
    house = _write_house(tmp_path / "cat", "h1", 1)

    async def go():
        s = _store(tmp_path)
        await s.init()

        async def refused(*_args, **_kwargs):
            raise LookupError("add_message refused")

        async def locked(*_args, **_kwargs):
            raise RuntimeError("database is locked")

        monkeypatch.setattr(s, "add_message", refused)
        monkeypatch.setattr(s, "delete_project", locked)
        with pytest.raises(LookupError):
            await load_house(s, led, house)

    with caplog.at_level(logging.ERROR, logger="cadless.catalog.loader"):
        run(go())

    # The log is the only record that a row was left behind.
    assert any("h1" in r.getMessage() and r.levelno == logging.ERROR for r in caplog.records)


def test_a_baked_file_is_not_copied_through_a_link_at_its_name(tmp_path):
    """Made new in the version's directory: a link already at its name is refused,
    not written through."""
    from cadless.catalog.loader import _copy_artifact

    secret = tmp_path / "secret"
    secret.write_bytes(b"kept")
    baked = tmp_path / "model.step"
    baked.write_bytes(b"STEP")
    version_dir = tmp_path / "version"
    version_dir.mkdir()
    (version_dir / "model.step").symlink_to(secret)

    class _Versions:
        def version_artifact_dir(self, version_id):
            return str(version_dir)

    with pytest.raises(FileExistsError):
        _copy_artifact(_Versions(), 1, baked, "model.step")
    assert secret.read_bytes() == b"kept"


def test_a_kind_taken_back_out_is_not_removed_through_a_link_in_place_of_its_directory(
    tmp_path, monkeypatch
):
    from cadless.catalog import loader as loader_module

    house = _write_parts_item(tmp_path / "cat", "parts", {"glb": b"glb-0", "glb:1": None})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "model_p0.glb").write_bytes(b"not the item's")
    real_copy = loader_module._copy_artifact

    def copy_then_swap_the_directory(store, version_id, src, filename):
        dst = real_copy(store, version_id, src, filename)
        if dst is None:
            directory = Path(store.version_artifact_dir(version_id))
            directory.rename(tmp_path / "moved")
            directory.symlink_to(elsewhere)
        return dst

    monkeypatch.setattr(loader_module, "_copy_artifact", copy_then_swap_the_directory)

    async def go():
        s = _store(tmp_path)
        await s.init()
        with pytest.raises(OSError):
            await load_house(s, Ledger(tmp_path / "ledger.json"), house)

    run(go())
    assert (elsewhere / "model_p0.glb").read_bytes() == b"not the item's"


def test_a_baked_file_is_not_copied_into_a_link_in_place_of_the_version_s_directory(tmp_path):
    from cadless.catalog.loader import _copy_artifact

    baked = tmp_path / "model.step"
    baked.write_bytes(b"STEP")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "version").symlink_to(elsewhere)

    class _Versions:
        def version_artifact_dir(self, version_id):
            return str(tmp_path / "version")

    with pytest.raises(OSError):
        _copy_artifact(_Versions(), 1, baked, "model.step")
    assert list(elsewhere.iterdir()) == []
