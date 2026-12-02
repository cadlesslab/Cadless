"""An import keeps what the engine rebuilt from each step, never the package's own files.

ADR-0011 rule 2. The rebuild itself (caps, clocks, keys) is not what is tested
here; this is what an import does with it, and with its refusals, at the
importer and at the route.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import time
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.routers import packages as packages_router
from cadless.catalog import importer
from cadless.catalog.importer import (
    CatalogImportConflict,
    CatalogImportError,
    CatalogImportNoBuilder,
    CatalogImportTooLarge,
    import_package,
    imported_catalog_root,
)
from cadless.catalog.manifest import load_manifest
from cadless.catalog.pack import read_cls
from cadless.config import settings
from cadless.pipeline import Rebuild
from cadless.store import Store
from cadless.worker import ExecResult
from tests.cls_fixtures import FakeRebuild, rebuild_without_a_worker

STEP = "from build123d import Box\n\nresult = Box(10, 10, 10)\n"
PACKAGED_STL = b"solid what the package says\n"


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "bundled")
    (tmp_path / "data").mkdir()


def carried(
    steps: int = 1,
    *,
    domain: str = "mechanical",
    thumbnail: str = "artifacts/thumbnail.png",
    extra: dict[str, bytes] | None = None,
    codes: dict[int, str] | None = None,
) -> bytes:
    """A package of ``steps`` steps, each carrying an STL that is not what it builds.

    Each step's code is ``STEP`` unless ``codes`` gives another for its index.
    """
    entries = {thumbnail: b"\x89PNG\r\n", **(extra or {})}
    manifest_steps = []
    for index in range(1, steps + 1):
        entries[f"steps/{index:02}.py"] = (codes or {}).get(index, STEP).encode()
        entries[f"artifacts/{index:02}/model.stl"] = PACKAGED_STL
        manifest_steps.append(
            {
                "index": index,
                "instruction": f"Step {index}.",
                "code": f"steps/{index:02}.py",
                "artifacts": {"stl": f"artifacts/{index:02}/model.stl"},
                "geometry": {"volume": 1.0, "bbox": [1.0, 1.0, 1.0]},
            }
        )
    entries["cls.json"] = json.dumps(
        {
            "format_version": 1,
            "content_version": "1.0.0",
            "license": "MIT",
            "title": "Kit",
            "included_fields": ["artifacts", "steps"],
            "cadless_manifest": {
                "id": "kit",
                "name": "Kit",
                "domain": domain,
                "thumbnail": thumbnail,
                "steps": manifest_steps,
            },
        }
    ).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, blob in entries.items():
            out.writestr(name, blob)
    return buffer.getvalue()


def nothing_imported() -> bool:
    root = imported_catalog_root()
    return not root.exists() or not list(root.glob("*/*/manifest.json"))


def nothing_staged() -> bool:
    staging = Path(settings.data_dir) / ".importing"
    return not staging.exists() or not list(staging.iterdir())


def test_an_import_keeps_the_rebuild_s_files_and_none_of_the_package_s(tmp_path):
    result = import_package(read_cls(carried()), origin="a file", rebuild=FakeRebuild())

    manifest = load_manifest(result.item_dir)
    stl = result.item_dir / manifest.steps[0].artifacts["stl"]
    assert stl.read_bytes() == FakeRebuild.bytes_for(STEP, "stl")
    on_disk = [p.read_bytes() for p in result.item_dir.rglob("*") if p.is_file()]
    assert PACKAGED_STL not in on_disk


def test_the_size_recorded_is_the_rebuild_s_not_the_package_s(tmp_path):
    rebuild = FakeRebuild(volume=27.0, bbox=(3.0, 3.0, 3.0))

    result = import_package(read_cls(carried()), origin="a file", rebuild=rebuild)

    geometry = load_manifest(result.item_dir).steps[0].geometry
    assert (geometry.volume, geometry.bbox) == (27.0, (3.0, 3.0, 3.0))


def test_the_thumbnail_is_drawn_from_the_rebuild_not_taken_from_the_package(tmp_path):
    result = import_package(read_cls(carried()), origin="a file", rebuild=FakeRebuild())

    manifest = load_manifest(result.item_dir)
    picture = (result.item_dir / manifest.thumbnail).read_bytes()
    assert picture.startswith(b"\x89PNG\r\n\x1a\n")
    assert picture != b"\x89PNG\r\n"


def test_a_rebuild_that_left_no_mesh_to_draw_imports_without_a_thumbnail(tmp_path):
    rebuild = FakeRebuild(files={"model.glb": b"glb"})

    result = import_package(read_cls(carried()), origin="a file", rebuild=rebuild)

    assert load_manifest(result.item_dir).thumbnail is None
    assert not list(result.item_dir.rglob("*.png"))


def test_a_package_naming_a_file_where_a_rebuild_writes_still_imports(tmp_path):
    """The rebuild writes each step under ``artifacts/step-<n>/``, and a package
    names its files anything it likes under ``artifacts/``."""
    package = carried(thumbnail="artifacts/step-1/model.stl")

    result = import_package(read_cls(package), origin="a file", rebuild=FakeRebuild())

    stl = result.item_dir / load_manifest(result.item_dir).steps[0].artifacts["stl"]
    assert stl.read_bytes() == FakeRebuild.bytes_for(STEP, "stl")


def test_a_package_s_transcript_files_are_not_written(tmp_path):
    """A package may carry files under ``transcript/`` too, which nothing reads;
    written, they would be a stranger's bytes inside the item."""
    extra = {"transcript/model.stl": PACKAGED_STL, "transcript/notes.html": b"<script>"}

    result = import_package(read_cls(carried(extra=extra)), origin="a file", rebuild=FakeRebuild())

    written = {p.relative_to(result.item_dir).as_posix() for p in result.item_dir.rglob("*")}
    assert not any(name.startswith("transcript") for name in written)
    assert (result.item_dir / "steps" / "01.py").read_text() == STEP


def test_a_rebuild_whose_motion_would_not_play_is_refused_and_leaves_nothing(tmp_path):
    """Checked as the catalog will load it, before it is put where the catalog
    looks: otherwise the item would hold its id while every load refused it."""
    for_three = json.dumps(
        {"order": [0, 1, 2], "releases": [[], [0, 0, 1], [0, 0, 1]], "stretch": [1, 1, 1]}
    ).encode()
    rebuild = FakeRebuild(
        files={"model_p0.glb": b"a", "model_p1.glb": b"b", "assembly.json": for_three}
    )

    with pytest.raises(CatalogImportError, match="would not load"):
        import_package(read_cls(carried()), origin="a file", rebuild=rebuild)

    assert nothing_imported()
    assert nothing_staged()


def test_a_mesh_past_the_drawing_bound_is_imported_without_a_thumbnail(tmp_path, monkeypatch):
    monkeypatch.setattr(importer, "DRAWN_MOST_BYTES", 100)

    result = import_package(read_cls(carried()), origin="a file", rebuild=FakeRebuild())

    assert load_manifest(result.item_dir).thumbnail is None


def test_a_mesh_the_drawing_fails_on_is_imported_without_a_thumbnail(tmp_path):
    rebuild = FakeRebuild(files={"model.obj": b"v 0 0 0\nf 99 1 1\n"})

    result = import_package(read_cls(carried()), origin="a file", rebuild=rebuild)

    assert load_manifest(result.item_dir).thumbnail is None


def test_every_step_is_rebuilt_at_its_domain_s_scale(tmp_path):
    """A house is authored in metres, so its files are written a thousand times
    larger than the numbers in its code."""
    calls = []

    def rebuild(code, **kwargs):
        calls.append(kwargs["export_scale"])
        return FakeRebuild()(code, **kwargs)

    import_package(read_cls(carried(2, domain="house")), origin="a file", rebuild=rebuild)

    assert calls == [1000.0, 1000.0]


def test_a_step_that_no_longer_builds_refuses_the_package_and_leaves_nothing(tmp_path):
    def rebuild(code, *, export_dir, **_):
        res = ExecResult(ok=False, error="NameError: name 'Box' is not defined")
        return Rebuild(res, False, res.error, None, None)

    with pytest.raises(CatalogImportError, match="step 1 no longer builds") as refused:
        import_package(read_cls(carried()), origin="a file", rebuild=rebuild)

    assert type(refused.value) is CatalogImportError
    assert nothing_imported()
    assert nothing_staged()


def test_a_package_past_the_step_cap_is_refused_as_too_large(tmp_path):
    rebuild = FakeRebuild()

    with pytest.raises(CatalogImportTooLarge):
        import_package(read_cls(carried(33)), origin="a file", rebuild=rebuild)

    assert rebuild.codes == []
    assert nothing_imported()


class _ReadsRecorded(Mapping[str, bytes]):
    """A package's entries, recording every name whose bytes are read."""

    def __init__(self, entries: Mapping[str, bytes]) -> None:
        self.entries = dict(entries)
        self.read: list[str] = []

    def __getitem__(self, name: str) -> bytes:
        self.read.append(name)
        return self.entries[name]

    def __contains__(self, name: object) -> bool:
        return name in self.entries

    def __iter__(self) -> Iterator[str]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


def test_a_package_past_the_step_cap_is_refused_before_any_step_s_code_is_read(tmp_path):
    """The manifest says how many steps there are; the code they name is not needed
    to refuse a package for having too many."""
    package = read_cls(carried(33))
    entries = _ReadsRecorded(package.entries)

    with pytest.raises(CatalogImportTooLarge):
        import_package(replace(package, entries=entries), origin="a file", rebuild=FakeRebuild())

    assert [name for name in entries.read if name.startswith("steps/")] == []


def test_a_step_whose_code_is_past_the_cap_is_refused_before_anything_is_built(tmp_path):
    rebuild = FakeRebuild()
    package = carried(2, codes={2: STEP + "#" * (1024 * 1024)})

    with pytest.raises(CatalogImportTooLarge, match="step 2's code"):
        import_package(read_cls(package), origin="a file", rebuild=rebuild)

    assert rebuild.codes == []


def test_each_step_s_code_is_read_only_when_its_turn_to_be_built_comes(tmp_path, monkeypatch):
    """Read up front, a package whose steps all name one file would hold that
    file once for every step."""
    events = []
    reader = importer.step_code_path

    def reading(item, step):
        events.append(f"read {step.index}")
        return reader(item, step)

    monkeypatch.setattr(importer, "step_code_path", reading)
    fake = FakeRebuild()

    def rebuild(code, **kwargs):
        events.append(f"build {len(fake.codes) + 1}")
        return fake(code, **kwargs)

    import_package(read_cls(carried(2)), origin="a file", rebuild=rebuild)

    assert events == ["read 1", "build 1", "read 2", "build 2"]


def test_with_no_build_worker_nothing_is_imported(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "worker_url", "")

    with pytest.raises(CatalogImportNoBuilder):
        import_package(read_cls(carried()), origin="a file")

    assert nothing_imported()
    assert nothing_staged()


def test_each_step_s_key_or_why_it_has_none_is_recorded(tmp_path, monkeypatch):
    keyed = 'params = {"w": 10.0}\nresult = Box(params["w"], 1, 1)\n'

    def two_steps(codes, out_dir, **kwargs):
        return real([keyed, codes[1]], out_dir, **{**kwargs, "rebuild": FakeRebuild()})

    real = importer.rebuild_steps
    monkeypatch.setattr(importer, "rebuild_steps", two_steps)

    result = import_package(read_cls(carried(2)), origin="a file")

    record = json.loads((result.item_dir / "source.json").read_text())["rebuilt"]
    first, second = record["steps"]
    assert first["index"] == 1 and len(first["key"]) == 64 and "unkeyed" not in first
    assert second["index"] == 2 and second["key"] is None and second["unkeyed"]


def test_an_arrival_cannot_record_a_rebuild_it_did_not_witness(tmp_path):
    with pytest.raises(CatalogImportError):
        import_package(
            read_cls(carried()),
            origin="a file",
            recorded={"rebuilt": {"steps": [{"index": 1, "key": "0" * 64}]}},
            rebuild=FakeRebuild(),
        )

    assert nothing_imported()


@pytest.fixture
def client(tmp_path):
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    with TestClient(create_app(store=store)) as c:
        yield c


def post(client: TestClient, payload: bytes, **params: str):
    return client.post(
        "/packages/import",
        content=payload,
        headers={"Content-Type": "application/octet-stream"},
        params=params,
    )


def test_the_route_answers_unavailable_with_no_build_worker(client, monkeypatch):
    monkeypatch.setattr(settings, "worker_url", "")

    out = post(client, carried())

    assert out.status_code == 503
    assert "build worker" in out.json()["detail"]
    assert nothing_imported()


def test_the_route_answers_too_large_past_the_step_cap(client, monkeypatch):
    fake = rebuild_without_a_worker(monkeypatch)

    out = post(client, carried(33))

    assert out.status_code == 413
    assert fake.codes == []


def test_replacing_an_imported_item_rebuilds_each_step_once(tmp_path, monkeypatch):
    """The replace path stages the package, rebuilding it, and only then meets the
    item already here, makes room and places what it staged."""
    fake = rebuild_without_a_worker(monkeypatch)
    payload = carried(2)

    async def go():
        store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
        await store.init()
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock()))
        )
        placing = {"store": store, "expected_digest": None}
        await packages_router.place_package(request, origin="first.cls", payload=payload, **placing)
        fake.codes.clear()
        await packages_router.place_package(
            request, origin="again.cls", payload=payload, overwrite=True, **placing
        )

    asyncio.run(go())

    assert len(fake.codes) == 2


def _place(tmp_path, payload: bytes, *, overwrite: bool, store=None):
    """Run ``payload`` through `place_package`, as the route does and as a build
    that fetched the package from some service does."""

    async def go():
        nonlocal store
        if store is None:
            store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
            await store.init()
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock()))
        )
        return await packages_router.place_package(
            request,
            origin="a file",
            payload=payload,
            store=store,
            expected_digest=None,
            overwrite=overwrite,
        )

    return asyncio.run(go())


def test_a_taken_id_is_refused_before_anything_is_built(client, monkeypatch):
    """Without a replacement asked for, a refusal for the name costs no build:
    anyone can post to the route, and a build holds the worker."""
    fake = rebuild_without_a_worker(monkeypatch)
    assert post(client, carried()).status_code == 200
    fake.codes.clear()

    out = post(client, carried())

    assert out.status_code == 409
    assert fake.codes == []


def test_a_replacement_of_a_bundled_item_is_refused_before_anything_is_built(tmp_path, monkeypatch):
    """A bundled item in the way refuses a replacement whatever the package is."""
    fake = rebuild_without_a_worker(monkeypatch)
    bundled = settings.domain_catalog_dir("mechanical") / "kit"
    (bundled / "steps").mkdir(parents=True)
    (bundled / "steps" / "01.py").write_text(STEP)
    manifest = {
        "id": "kit",
        "name": "Kit",
        "domain": "mechanical",
        "steps": [{"index": 1, "instruction": "A kit.", "code": "steps/01.py"}],
    }
    (bundled / "manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(HTTPException) as refused:
        _place(tmp_path, carried(), overwrite=True)

    assert refused.value.status_code == 403
    assert fake.codes == []
    assert nothing_staged()


def test_a_replacement_whose_manifest_names_a_file_it_lacks_is_refused_as_bad(tmp_path):
    """Asked to replace, the package is read for what it would displace before
    it is staged, and a package refused there is still the sender's to fix."""
    with zipfile.ZipFile(io.BytesIO(carried())) as package:
        entries = {name: package.read(name) for name in package.namelist()}
    meta = json.loads(entries["cls.json"])
    meta["cadless_manifest"]["steps"].append(
        {"index": 2, "instruction": "Step 2.", "code": "steps/02.py"}
    )
    entries["cls.json"] = json.dumps(meta).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, blob in entries.items():
            out.writestr(name, blob)

    with pytest.raises(HTTPException) as refused:
        _place(tmp_path, buffer.getvalue(), overwrite=True)

    assert refused.value.status_code == 400


class _TakenWhileRebuilding:
    """A rebuild during which another import puts the same package in place."""

    def __init__(self, payload: bytes):
        self.payload = payload
        self.fake = FakeRebuild()
        self.raced = False

    def __call__(self, code, **kwargs):
        if not self.raced:
            self.raced = True
            import_package(read_cls(self.payload), origin="the other", rebuild=FakeRebuild())
        return self.fake(code, **kwargs)


def test_an_import_whose_place_is_taken_while_it_rebuilds_leaves_nothing_staged(tmp_path):
    racing = _TakenWhileRebuilding(carried())

    with pytest.raises(CatalogImportConflict):
        import_package(read_cls(carried()), origin="a file", rebuild=racing)

    assert nothing_staged()


def test_a_route_import_whose_place_is_taken_while_it_rebuilds_leaves_nothing_staged(
    tmp_path, monkeypatch
):
    """The refusal comes after staging, and a leftover would stay on the data
    volume with nothing to remove it."""
    racing = _TakenWhileRebuilding(carried())
    real = importer.rebuild_steps
    monkeypatch.setattr(
        importer,
        "rebuild_steps",
        lambda codes, out, **kw: real(codes, out, **{**kw, "rebuild": racing}),
    )

    with pytest.raises(HTTPException) as refused:
        _place(tmp_path, carried(), overwrite=False)

    assert refused.value.status_code == 409
    assert nothing_staged()


def _replaced(tmp_path, monkeypatch, second: bytes, rebuild) -> tuple[int, bool]:
    """Import a one-step kit, then ask to replace it with ``second``, rebuilt by
    ``rebuild``: the status the replacement got, and whether the kit is still
    in the catalog."""
    current = {"rebuild": FakeRebuild()}
    real = importer.rebuild_steps
    monkeypatch.setattr(
        importer,
        "rebuild_steps",
        lambda codes, out, **kw: real(codes, out, **{**kw, "rebuild": current["rebuild"]}),
    )

    async def go():
        store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
        await store.init()
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock()))
        )
        placing = {"store": store, "expected_digest": None}
        await packages_router.place_package(
            request, origin="first.cls", payload=carried(), **placing
        )
        current["rebuild"] = rebuild
        try:
            await packages_router.place_package(
                request, origin="again.cls", payload=second, overwrite=True, **placing
            )
            status = 200
        except HTTPException as exc:
            status = exc.status_code
        held = "kit" in (await store.catalog_item_ids()).values()
        return status, held and not nothing_imported()

    return asyncio.run(go())


def _no_longer_builds(code, *, export_dir, **_):
    res = ExecResult(ok=False, error="NameError: name 'Box' is not defined")
    return Rebuild(res, False, res.error, None, None)


def _worker_busy(code, *, export_dir, **_):
    res = ExecResult(ok=False, unavailable=True, error="busy")
    return Rebuild(res, False, res.error, None, None)


def test_a_replacement_past_the_step_cap_leaves_the_copy_that_was_there(tmp_path, monkeypatch):
    """Making room removes the copy there, so it waits until the replacement is
    rebuilt: removed first, a refused replacement would leave neither."""
    assert _replaced(tmp_path, monkeypatch, carried(33), FakeRebuild()) == (413, True)


def test_a_replacement_that_no_longer_builds_leaves_the_copy_that_was_there(tmp_path, monkeypatch):
    assert _replaced(tmp_path, monkeypatch, carried(), _no_longer_builds) == (400, True)


def test_a_replacement_no_worker_can_take_leaves_the_copy_that_was_there(tmp_path, monkeypatch):
    assert _replaced(tmp_path, monkeypatch, carried(), _worker_busy) == (503, True)


def test_a_replacement_whose_placing_fails_keeps_the_copy_that_was_there(tmp_path, monkeypatch):
    """Making room moves the copy here aside, and only a placement that worked
    removes it: removed first, a placement that then failed would leave neither."""
    rebuild_without_a_worker(monkeypatch)
    placing = packages_router.place_staged
    calls = []

    def fails_once_room_is_made(staged, **kwargs):
        calls.append(staged)
        if len(calls) == 2:
            raise importer.CatalogImportUnavailable("could not write the imported catalog")
        return placing(staged, **kwargs)

    async def go():
        store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
        await store.init()
        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(import_gate=asyncio.Lock()))
        )
        placing_in = {"store": store, "expected_digest": None}
        await packages_router.place_package(
            request, origin="first.cls", payload=carried(), **placing_in
        )
        monkeypatch.setattr(packages_router, "place_staged", fails_once_room_is_made)
        with pytest.raises(HTTPException):
            await packages_router.place_package(
                request, origin="again.cls", payload=carried(), overwrite=True, **placing_in
            )
        return "kit" in (await store.catalog_item_ids()).values()

    assert asyncio.run(go()) and not nothing_imported()


def test_a_replacement_leaves_nothing_of_the_copy_it_replaced(tmp_path, monkeypatch):
    assert _replaced(tmp_path, monkeypatch, carried(), FakeRebuild()) == (200, True)
    assert nothing_staged()


def _rebuilt_by(monkeypatch, rebuild) -> None:
    real = importer.rebuild_steps
    monkeypatch.setattr(
        importer,
        "rebuild_steps",
        lambda codes, out, **kw: real(codes, out, **{**kw, "rebuild": rebuild}),
    )


def test_a_worker_that_could_not_take_the_build_is_answered_with_when_to_ask_again(
    tmp_path, monkeypatch
):
    _rebuilt_by(monkeypatch, _worker_busy)

    with pytest.raises(HTTPException) as refused:
        _place(tmp_path, carried(), overwrite=False)

    assert refused.value.status_code == 503
    assert int(refused.value.headers["Retry-After"]) >= 1


def test_with_no_worker_at_all_the_answer_does_not_ask_to_be_sent_again(tmp_path, monkeypatch):
    """Asking again cannot help, and a 503 with Retry-After is a busy answer."""
    monkeypatch.setattr(settings, "worker_url", "")

    with pytest.raises(HTTPException) as refused:
        _place(tmp_path, carried(), overwrite=False)

    assert "Retry-After" not in (refused.value.headers or {})


def _leftover(name: str, *, age: float, under: Path | None = None) -> Path:
    """A directory as an interrupted import leaves one, last changed ``age`` seconds ago."""
    leftover = (under or Path(settings.data_dir) / ".importing") / name
    (leftover / "steps").mkdir(parents=True)
    (leftover / "steps" / "01.py").write_text(STEP)
    then = time.time() - age
    os.utime(leftover, (then, then))
    return leftover


TWO_HOURS = 2 * 3600.0


def test_a_start_removes_what_an_interrupted_import_left(tmp_path):
    leftover = _leftover("importing-x1", age=TWO_HOURS)
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")

    with TestClient(create_app(store=store)):
        pass

    assert not leftover.exists()


@pytest.mark.parametrize("name", ["importing-x1", "removing-x1", "replaced-x1"])
def test_each_kind_of_leftover_an_import_makes_is_removed(name):
    leftover = _leftover(name, age=TWO_HOURS)

    importer.remove_import_leftovers()

    assert not leftover.exists()


def test_a_leftover_young_enough_to_be_another_process_s_import_is_kept():
    """More than one api process can share the data directory."""
    leftover = _leftover("importing-x1", age=60.0)

    importer.remove_import_leftovers()

    assert leftover.exists()


def test_what_the_import_did_not_name_is_kept():
    other = _leftover("kept-by-someone", age=TWO_HOURS)

    importer.remove_import_leftovers()

    assert other.exists()


def test_a_staging_root_that_is_a_link_is_not_followed(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    kept = _leftover("importing-x1", age=TWO_HOURS, under=elsewhere)
    (Path(settings.data_dir) / ".importing").symlink_to(elsewhere)

    importer.remove_import_leftovers()

    assert kept.exists()


def test_a_package_at_the_step_cap_is_imported(tmp_path):
    rebuild = FakeRebuild()

    import_package(read_cls(carried(32)), origin="a file", rebuild=rebuild)

    assert len(rebuild.codes) == 32


@pytest.mark.build123d
def test_a_real_rebuild_keeps_a_real_build_s_files_and_size(tmp_path):
    """Through the build child itself, run beside this test as the worker would
    run it, so the files and size kept are a build's and not a stand-in's."""
    from cadless.pipeline import rebuild  # noqa: PLC0415 - the real one, on purpose

    result = import_package(read_cls(carried()), origin="a file", rebuild=rebuild)

    step = load_manifest(result.item_dir).steps[0]
    stl = (result.item_dir / step.artifacts["stl"]).read_bytes()
    # A binary STL: an 80-byte header, then the triangle count. A box is twelve.
    assert int.from_bytes(stl[80:84], "little") == 12
    assert step.geometry.volume == pytest.approx(1000.0)
    assert step.geometry.bbox == pytest.approx((10.0, 10.0, 10.0))
