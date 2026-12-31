"""A solid read back from the store measures as the one built (ADR-0011 rule 3).

Every solid the bundled catalog builds is stored as a kit carries it, unplaced,
measured as the worker measures the kit the store sends, and read back from the
store and measured again: what was recorded and what is read back must both be
the built solid's volume and box. The worker's measurer is run on solids with a
pole and an apex too, which no catalog step need hold.
"""

import base64
import contextlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import pytest
from build123d import Box, Cone, Pos, Solid, Sphere
from OCP.TopLoc import TopLoc_Location

from cadless import exporters, solid_store
from cadless._worker_child import _summarise
from cadless.assembly_tree import build_tree
from cadless.config import settings
from cadless.item_key import helpers_called, toolchain_identity
from cadless.script_runtime import run_script
from cadless.solid_bytes import decode, decode_kit, encode
from cadless.solid_store import (
    LEVELS,
    Measured,
    Measurement,
    Mesh,
    SolidRefused,
    SolidStore,
    kit_of,
    on_the_worker,
)
from cadless.worker import measure_locally
from tests.measuring import measures

pytestmark = pytest.mark.build123d

_CATALOG = Path(__file__).resolve().parents[1] / "catalog"

#: How near a solid read back from the store must measure to the one built: as
#: a fraction of each, on its volume and on each side of its box.
_TOLERANCE = 1e-9

#: The recipe every solid here is filed under, told apart by its param: what
#: is proved is the solid's round trip, not its key.
_RECIPE = 'params = {"n": 0}\nresult = Box(1, 1, 1)\n'


def _steps() -> list[Path]:
    return [
        manifest.parent / step["code"]
        for manifest in sorted(_CATALOG.glob("*-catalog/*/manifest.json"))
        for step in json.loads(manifest.read_text(encoding="utf-8"))["steps"]
    ]


_STEPS = _steps()


def _unplaced(solid) -> Solid:
    """``solid`` in its own frame, as a kit carries it: with no location at all.

    Not a location that moves it nowhere: the worker refuses any location on a
    solid sent, since only a part places one.
    """
    return Solid(solid.wrapped.Located(TopLoc_Location()))


def _facts(solid) -> Measured:
    """What a build reports of ``solid``, measured as the worker measures one.

    Taken as the summary gives it, not through the store's reader of facts: a
    reader that rounded or clamped them would do it to both sides of the
    comparison, and nothing would differ.
    """
    summary = _summarise(solid)
    return Measured(summary["volume"], tuple(summary["bbox"]), summary["manifold"])


@contextlib.contextmanager
def _written_into(held: int):
    """A directory to write in by path, its files then copied into the one ``held`` holds
    open, as the worker client takes a run's files into the one the store hands it."""
    with tempfile.TemporaryDirectory() as there:
        yield there
        for name in os.listdir(there):
            made = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=held)
            with open(Path(there) / name, "rb") as source, open(made, "wb") as copy:
                shutil.copyfileobj(source, copy)


def _in_this_process(solid: bytes, into: int) -> Measurement:
    """Measured and meshed as the worker's measure child does both, with no child."""
    shape = decode_kit(kit_of(solid))
    with _written_into(into) as there:
        exporters.export_glb(shape, there)
        levels = exporters.export_levels(shape, there)
    return Measurement(_facts(shape), tuple(Mesh.read(level) for level in levels))


def _meshes_held(store: SolidStore, stored) -> list[int]:
    """The triangles each of an entry's mesh files holds, finest first, counted from the files."""
    entry = store.entry(stored.key)
    return [exporters.glb_triangles(entry / name) for name in LEVELS]


def _differs(measured: Measured, built: Measured) -> bool:
    near = [
        math.isclose(a, b, rel_tol=_TOLERANCE)
        for a, b in zip((measured.volume, *measured.bbox), (built.volume, *built.bbox), strict=True)
    ]
    return not all(near) or measured.manifold != built.manifold


def _store(tmp_path: Path, measure) -> SolidStore:
    return SolidStore(
        tmp_path / "solids",
        staging_root=tmp_path / "staging",
        cap=settings.worker_file_max_bytes,
        measure=measure,
    )


def _put(store: SolidStore, solid, tmp_path: Path, n: int):
    source = tmp_path / "built" / str(n)
    source.mkdir(parents=True)
    (source / "solid.brep").write_bytes(encode(solid))
    return store.put(
        source,
        recipe=_RECIPE,
        params={"n": n},
        types={"n": "int"},
        built_on=toolchain_identity(helpers_called(_RECIPE)),
    )


def test_the_sweep_has_steps_to_build():
    # An empty sweep is skipped, not failed: a catalog moved away would leave it
    # proving nothing.
    assert _STEPS


@pytest.mark.parametrize(
    "step", _STEPS, ids=[str(s.relative_to(_CATALOG).with_suffix("")) for s in _STEPS]
)
def test_a_bundled_solid_read_back_from_the_store_measures_as_the_one_built(step, tmp_path):
    result = run_script(step.read_text(encoding="utf-8"), str(step))["result"]
    store = _store(tmp_path, _in_this_process)
    built = [
        (part.name, _unplaced(solid))
        for part in build_tree(result).parts
        for solid in part.solid.solids()
    ]

    differences = []
    for n, (name, solid) in enumerate(built):
        expected = _facts(solid)
        stored = _put(store, solid, tmp_path, n)
        back = decode((store.entry(stored.key) / "solid.brep").read_bytes())
        for how, measured in (("recorded", stored.measured), ("read back", _facts(back))):
            if _differs(measured, expected):
                differences.append(f"{name} {how}: {measured}, built {expected}")
        if _meshes_held(store, stored) != [mesh.triangles for mesh in stored.meshes]:
            differences.append(f"{name}'s meshes are not the ones recorded: {stored.meshes}")

    assert built
    assert differences == []


def _on_a_local_worker(kit, *, config, export_dir=None, kinds=None, check=None, levels=False):
    """``measure_solids`` as a worker answers it.

    With the HTTP, the worker's request model and its one-job guard between them
    left out, and the run's files copied into the directory the store holds open.
    """
    sent = kit | {"solids": [base64.b64encode(data).decode("ascii") for data in kit["solids"]]}
    with _written_into(export_dir) as there:
        return measure_locally(
            sent,
            export_dir=there,
            scale=1.0,
            check=check,
            kinds=kinds,
            config=config,
            levels=levels,
        )


@pytest.mark.parametrize(
    "shape",
    [lambda: Box(4, 2, 1), lambda: Sphere(5), lambda: Cone(5, 0, 10)],
    ids=["box", "sphere", "pointed-cone"],
)
@measures
def test_the_worker_records_what_the_stored_solid_measures(shape, monkeypatch, tmp_path):
    monkeypatch.setattr(solid_store, "measure_solids", _on_a_local_worker)
    solid = _unplaced(shape().solids()[0])
    store = _store(tmp_path, on_the_worker(settings.model_copy(update={"worker_url": ""})))

    stored = _put(store, solid, tmp_path, 0)

    assert not _differs(stored.measured, _facts(solid))


@measures
def test_a_solid_stored_through_the_worker_holds_its_meshes_coarser_each_level(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(solid_store, "measure_solids", _on_a_local_worker)
    store = _store(tmp_path, on_the_worker(settings.model_copy(update={"worker_url": ""})))

    stored = _put(store, _unplaced(Sphere(5).solids()[0]), tmp_path, 0)

    held = _meshes_held(store, stored)
    assert held == [mesh.triangles for mesh in stored.meshes]
    fine, lod1, lod2 = held
    assert lod2 < lod1 and lod1 * 4 <= fine


@measures
def test_a_solid_stored_placed_is_refused_rather_than_measured_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(solid_store, "measure_solids", _on_a_local_worker)
    store = _store(tmp_path, on_the_worker(settings.model_copy(update={"worker_url": ""})))

    with pytest.raises(SolidRefused, match="sent placed"):
        _put(store, (Pos(5, 0, 0) * Box(1, 1, 1)).solids()[0], tmp_path, 0)
    assert store.entry(store.key_of(_RECIPE, {"n": 0}, {"n": "int"})[0]) is None
