"""What replacing a received item leaves when it does not go through.

The replace path is reached only through ``place_package(overwrite=True)``. Two
copies stand in its way here: ``Kit``, a house item, and ``kit``, a mechanical
one, whose ids fold to the same directory name.
"""

from __future__ import annotations

import asyncio
import io
import itertools
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from backend.routers import packages as packages_router
from cadless.catalog import loader
from cadless.catalog.confined import ReadingBusy
from cadless.catalog.importer import imported_catalog_root, imported_domain_dir
from cadless.catalog.ledger import Ledger
from cadless.config import settings
from cadless.identity import LOCAL
from cadless.scoped_store import ScopedStore, system_view
from cadless.store import Store
from tests.cls_fixtures import rebuild_without_a_worker

STEP = "from build123d import Box\n\nresult = Box(10, 10, 10)\n"
#: The replacement's step, told apart from the copies it would replace.
OTHER = "from build123d import Box\n\nresult = Box(20, 10, 10)\n"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")
    (tmp_path / "data").mkdir()
    rebuild_without_a_worker(monkeypatch)


def _package(item_id: str, *, domain: str = "mechanical", code: str = STEP) -> bytes:
    entries = {
        "artifacts/thumbnail.png": b"\x89PNG\r\n",
        "steps/01.py": code.encode(),
        "artifacts/01/model.stl": b"solid x\n",
        "cls.json": json.dumps(
            {
                "format_version": 1,
                "content_version": "1.0.0",
                "license": "MIT",
                "title": "Kit",
                "included_fields": ["artifacts", "steps"],
                "cadless_manifest": {
                    "id": item_id,
                    "name": item_id,
                    "domain": domain,
                    "thumbnail": "artifacts/thumbnail.png",
                    "steps": [
                        {
                            "index": 1,
                            "instruction": "Step 1.",
                            "code": "steps/01.py",
                            "artifacts": {"stl": "artifacts/01/model.stl"},
                            "geometry": {"volume": 1.0, "bbox": [1.0, 1.0, 1.0]},
                        }
                    ],
                },
            }
        ).encode(),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, blob in entries.items():
            out.writestr(name, blob)
    return buffer.getvalue()


def _on_disk() -> dict[str, tuple[str, bool]]:
    """Each received item's directory: its id, and whether it holds the replacement."""
    root = imported_catalog_root()
    found = {}
    for manifest in sorted(root.glob("*/*/manifest.json")):
        code = "".join(p.read_text() for p in sorted(manifest.parent.glob("**/*.py")))
        found[str(manifest.parent.relative_to(root))] = (
            json.loads(manifest.read_text())["id"],
            "20, 10" in code,
        )
    return found


def _where(domain: str) -> str:
    return str((imported_domain_dir(domain) / "kit").relative_to(imported_catalog_root()))


def _set_aside() -> list[str]:
    staging = Path(settings.data_dir) / ".importing"
    return sorted(p.name.split("-")[0] for p in staging.iterdir()) if staging.exists() else []


def _loads_failing(monkeypatch, failing: dict) -> None:
    """The router's loads numbered in ``failing`` do what it maps them to instead."""
    count = itertools.count(1)
    load = packages_router.load_house

    async def numbered(*args, **kwargs):
        instead = failing.get(next(count))
        if instead is None:
            return await load(*args, **kwargs)
        if isinstance(instead, BaseException):
            raise instead
        return await instead(*args, **kwargs)

    monkeypatch.setattr(packages_router, "load_house", numbered)


def packages_router_gate(place) -> asyncio.Lock:
    """The import gate the placements made through ``place`` took."""
    return place.gate


def _run(tmp_path, steps):
    async def go():
        store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
        await store.init()
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock()))
        )

        async def place(payload: bytes, *, overwrite: bool = False):
            place.gate = request.app.state.import_gate
            return await packages_router.place_package(
                request,
                store=ScopedStore(store, LOCAL),
                payload=payload,
                origin="x.cls",
                expected_digest=None,
                overwrite=overwrite,
            )

        return await steps(store, place)

    return asyncio.run(go())


def _entry(store: Store, item_id: str) -> dict | None:
    return Ledger(Path(store.db_path).parent / "catalog-ledger.json").get(item_id)


def test_a_replacement_whose_load_has_no_turn_at_reading_leaves_what_it_replaced_as_it_was(
    tmp_path, monkeypatch
):
    """A load reads the item's node, which for an opened kit waits for a reading's
    turn. The replaced copy's records were cleared before that load, so one
    that got no turn put the copy back with no project and no ledger entry,
    then loaded it again under the import gate, waiting for another turn; with
    none, it sat on disk listed nowhere until the next start made it a new
    project, which a copy made from the old one no longer links back to.

    The records now stay until the replacement has loaded: the copy keeps its
    project, its entry and its copies' links, and nothing is read to put it back.
    """
    reads: list[str] = []

    def no_turn(house_dir, manifest, code, size, wait=None):
        reads.append(manifest.id)
        raise ReadingBusy("this machine is busy reading other code")

    async def steps(store, place):
        await place(_package("kit"))
        (project_id,) = await store.catalog_item_ids()
        copy = await store.clone_project(project_id, owner=LOCAL.key)
        before = (await store.catalog_item_ids(), _entry(store, "kit"))
        monkeypatch.setattr(loader, "_node_of", no_turn)
        with pytest.raises(HTTPException) as refused:
            await place(_package("kit", code=OTHER), overwrite=True)
        gate_free = not packages_router_gate(place).locked()
        after = (await store.catalog_item_ids(), _entry(store, "kit"))
        source = (await store.get_project(copy.id)).derived_from_project_id
        return before, after, refused.value, source, project_id, gate_free

    before, after, refused, source, project_id, gate_free = _run(tmp_path, steps)

    assert refused.status_code == 503
    assert "Retry-After" in refused.headers
    # One reading asked for, the replacement's: none to put the copy back.
    assert reads == ["kit"]
    assert gate_free
    assert after == before
    assert list(after[0]) == [project_id] == [source]
    assert after[1] is not None
    assert _on_disk() == {_where("mechanical"): ("kit", False)}
    assert _set_aside() == []


def test_a_replacement_that_stops_once_its_project_is_made_gives_the_copy_its_records_back(
    tmp_path, monkeypatch
):
    """Past its reading a load can still stop, on the database or the disk: the
    copy it replaces is set aside for it, not cleared, and comes back as the
    project it was, with the ledger entry it had."""

    async def steps(store, place):
        await place(_package("kit"))
        before = (await store.catalog_item_ids(), _entry(store, "kit"))

        async def stops(*args, **kwargs):
            # The replacement's project stands, and the copy's is set aside.
            marks = sorted((await store.catalog_item_ids()).values())
            assert marks == sorted([loader._SET_ASIDE + "kit", "kit"]), marks
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(Store, "add_version", stops)
        with pytest.raises(OSError, match="No space"):
            await place(_package("kit", code=OTHER), overwrite=True)
        return before, (await store.catalog_item_ids(), _entry(store, "kit"))

    before, after = _run(tmp_path, steps)

    assert after == before
    assert _on_disk() == {_where("mechanical"): ("kit", False)}
    assert _set_aside() == []


def test_a_start_settles_what_a_replacement_cut_short_left_set_aside(tmp_path):
    """A process killed while it replaces a loaded item leaves that item's project
    set aside, answering to no id. A start gives it its id back where the
    replacement never loaded, to be compared with what is on disk like any
    loaded item, and removes it where the replacement did."""

    async def steps(store, place):
        await place(_package("kit"))
        await place(_package("other"))
        ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json")
        loaded = {item: project for project, item in (await store.catalog_item_ids()).items()}
        # Cut short before the replacement of "kit" loaded...
        await store.set_catalog_item_id(loaded["kit"], loader._SET_ASIDE + "kit")
        # ...and after the replacement of "other" did.
        await store.set_catalog_item_id(loaded["other"], loader._SET_ASIDE + "other")
        replacement = await system_view(store).create_project("other", catalog_item_id="other")

        await loader.settle_set_aside(store, ledger)

        return loaded, replacement.id, await store.catalog_item_ids()

    loaded, replacement, after = _run(tmp_path, steps)

    assert after == {loaded["kit"]: "kit", replacement: "other"}


#: An id a release before this one took: every import has held an id to 128
#: characters, and none held it to what those characters are.
TAKEN_BEFORE = "\x1freplaced\x1fkit"


def test_no_id_an_import_ever_took_reads_as_a_copy_set_aside(tmp_path):
    """A set-aside copy is told from a loaded item by what stands before its id.
    Were that something an id could open with, an item named for it would be
    removed by the replacement of the item it names, and given that item's id
    by a start."""
    from cadless.catalog.importer import MAX_ITEM_ID_LENGTH

    async def steps(store, place):
        ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json")
        old = await system_view(store).create_project("old", catalog_item_id=TAKEN_BEFORE)
        await place(_package("kit"))
        await place(_package("kit", code=OTHER), overwrite=True)
        replaced = await store.catalog_item_ids()
        # A start that finds the item's entry and nothing answering to its id.
        (kit,) = [project for project, item in replaced.items() if item == "kit"]
        await store.set_catalog_item_id(kit, None)
        await loader.settle_set_aside(store, ledger)
        return old.id, replaced, await store.catalog_item_ids()

    old, replaced, settled = _run(tmp_path, steps)

    assert replaced[old] == TAKEN_BEFORE and sorted(replaced.values()) == [TAKEN_BEFORE, "kit"]
    assert settled == {old: TAKEN_BEFORE}
    assert len(loader._SET_ASIDE) > MAX_ITEM_ID_LENGTH


@pytest.mark.parametrize(
    "item_id",
    [TAKEN_BEFORE, "kit\n", " kit", "kit\u00a0two", "kit\u200b", "k\tit", "kit\u2028"],
    ids=repr,
)
def test_an_import_refuses_an_id_holding_what_cannot_be_seen(tmp_path, item_id):
    """An id is shown, compared and written into a path's name: one that holds a
    control or format character, or space other than a plain one inside it,
    reads as another id does. Refused as the package's, with nothing placed."""

    async def steps(store, place):
        with pytest.raises(HTTPException) as refused:
            await place(_package(item_id))
        return refused.value, await store.catalog_item_ids()

    refused, loaded = _run(tmp_path, steps)

    assert refused.status_code == 400, refused.detail
    assert "item id" in refused.detail and "cannot be seen" in refused.detail
    assert loaded == {} and _on_disk() == {}


def test_an_id_with_a_plain_space_inside_it_is_imported(tmp_path):
    """policy lock: an id's plain spaces are left alone, since ids written
    before this check may hold one and a kit replaced or sent again is taken by
    its id. Losing it refuses kits that imported the day before."""

    async def steps(store, place):
        placed = await place(_package("wall kit"))
        return placed, await store.catalog_item_ids()

    placed, loaded = _run(tmp_path, steps)

    assert loaded == {placed["project_id"]: "wall kit"}


def test_an_item_on_disk_whose_id_reads_as_a_copy_set_aside_is_not_loaded(tmp_path):
    """A catalog directory is the operator's, and is held to no length: an id
    there that opens as a set-aside copy's does is refused in a sentence, not
    loaded to be removed by the next start."""

    async def steps(store, place):
        placed = await place(_package("kit"))
        where = imported_domain_dir("mechanical") / "kit"
        manifest = json.loads((where / "manifest.json").read_text())
        manifest["id"] = loader._SET_ASIDE + "kit"
        (where / "manifest.json").write_text(json.dumps(manifest))
        ledger = Ledger(Path(store.db_path).parent / "catalog-ledger.json")
        with pytest.raises(ValueError, match="set aside"):
            await loader.load_house(system_view(store), ledger, where)
        return placed, await store.catalog_item_ids()

    placed, loaded = _run(tmp_path, steps)

    assert loaded == {placed["project_id"]: "kit"}


def test_a_record_that_cannot_be_cleared_once_the_replacement_loaded_does_not_refuse_it(
    tmp_path, monkeypatch, caplog
):
    """Two copies stand in the way, of two ids. The package's own is replaced by
    its load; the other's record is cleared after, and where that fails the
    replacement is in all the same: it is said in the log, not as a refusal of
    an import that landed."""
    clear = packages_router.clear_house

    async def fails(store, ledger, house_id):
        await clear(store, ledger, house_id)
        raise OSError("the disk said no")

    async def steps(store, place):
        await place(_package("Kit", domain="house"))
        await place(_package("kit"))
        monkeypatch.setattr(packages_router, "clear_house", fails)
        placed = await place(_package("Kit", code=OTHER), overwrite=True)
        return placed, await store.catalog_item_ids()

    placed, after = _run(tmp_path, steps)

    assert after == {placed["project_id"]: "Kit"}
    assert "could not clear its record" in caplog.text
    assert _on_disk() == {_where("mechanical"): ("Kit", True)}
    assert _set_aside() == []


def test_a_copy_that_cannot_be_put_back_leaves_the_failed_replacement_unlisted(
    tmp_path, monkeypatch
):
    """Taking the replacement back out failed, so the copy cannot go back in its
    place: it is kept aside, and the replacement, whose load failed, is not loaded
    in its stead."""
    _loads_failing(monkeypatch, {2: TypeError("a manifest this loader cannot read")})

    def stays(_item_dir):
        raise OSError(30, "Read-only file system")

    async def steps(store, place):
        await place(_package("kit"))
        monkeypatch.setattr(packages_router, "discard_item_dir", stays)
        with pytest.raises(TypeError):
            await place(_package("kit", code=OTHER), overwrite=True)
        return await store.catalog_item_ids()

    after = _run(tmp_path, steps)

    assert after == {}
    assert _set_aside() == ["unrestored"]
    kept = list((Path(settings.data_dir) / ".importing").glob("unrestored-*/kit/**/*.py"))
    assert kept and all("20, 10" not in p.read_text() for p in kept)


def test_a_replacement_cancelled_while_it_loads_leaves_the_copy_it_replaced(tmp_path, monkeypatch):
    async def cancelled(*_args, **_kwargs):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    _loads_failing(monkeypatch, {2: cancelled})

    async def steps(store, place):
        await place(_package("kit"))
        before = await store.catalog_item_ids()
        with pytest.raises(asyncio.CancelledError):
            await place(_package("kit", code=OTHER), overwrite=True)
        return before, await store.catalog_item_ids()

    before, after = _run(tmp_path, steps)

    assert list(after.values()) == ["kit"]
    # As the project it was, not loaded again as a new one.
    assert after == before
    assert _on_disk() == {_where("mechanical"): ("kit", False)}
    assert _set_aside() == []


def test_a_replacement_that_loads_leaves_nothing_of_either_copy_it_replaced(tmp_path):
    async def steps(store, place):
        await place(_package("Kit", domain="house"))
        await place(_package("kit"))
        await place(_package("Kit", code=OTHER), overwrite=True)
        return await store.catalog_item_ids()

    after = _run(tmp_path, steps)

    assert list(after.values()) == ["Kit"]
    assert _on_disk() == {_where("mechanical"): ("Kit", True)}
    assert _set_aside() == []
