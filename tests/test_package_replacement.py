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
from cadless.catalog.importer import imported_catalog_root, imported_domain_dir
from cadless.config import settings
from cadless.identity import LOCAL
from cadless.scoped_store import ScopedStore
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


def _run(tmp_path, steps):
    async def go():
        store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
        await store.init()
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock()))
        )

        async def place(payload: bytes, *, overwrite: bool = False):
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


def test_a_clear_that_fails_part_way_puts_both_copies_back(tmp_path, monkeypatch):
    """The one whose record was cleared is loaded again; the one whose record
    stayed is skipped as loaded, and keeps its project."""
    clear = packages_router.clear_house
    cleared: list[str] = []

    async def the_second_fails(store, ledger, house_id):
        cleared.append(house_id)
        if len(cleared) == 2:
            raise OSError("the disk said no")
        return await clear(store, ledger, house_id)

    async def steps(store, place):
        await place(_package("Kit", domain="house"))
        await place(_package("kit"))
        before = await store.catalog_item_ids()
        monkeypatch.setattr(packages_router, "clear_house", the_second_fails)
        with pytest.raises(HTTPException) as refused:
            await place(_package("Kit", code=OTHER), overwrite=True)
        return before, refused.value, await store.catalog_item_ids()

    before, refused, after = _run(tmp_path, steps)

    assert refused.status_code == 500
    assert sorted(after.values()) == ["Kit", "kit"]
    assert [p for p, i in after.items() if i == "kit"] == [
        p for p, i in before.items() if i == "kit"
    ]
    assert _on_disk() == {_where("house"): ("Kit", False), _where("mechanical"): ("kit", False)}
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
        with pytest.raises(asyncio.CancelledError):
            await place(_package("kit", code=OTHER), overwrite=True)
        return await store.catalog_item_ids()

    after = _run(tmp_path, steps)

    assert list(after.values()) == ["kit"]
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
