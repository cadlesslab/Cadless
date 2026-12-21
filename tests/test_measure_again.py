"""A stored solid's verdict, measured again where no item script runs (ADR-0011 rule 3)."""

import base64
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from build123d import Box, Compound, Cylinder, Pos, Shell, Solid
from fastapi.testclient import TestClient

import worker.service as service
from cadless.assembly_tree import build_tree
from cadless.config import Settings
from cadless.solid_bytes import encode, encode_kit
from cadless.staging import open_run
from cadless.worker import measure_solids, run_code
from tests.measuring import measures


@pytest.fixture
def staging(monkeypatch, tmp_path):
    """The worker's staging root, with a clock long enough for the kernel to load."""
    root = tmp_path / "staging"
    monkeypatch.setenv("CADLESS_WORKER_STAGING_DIR", str(root))
    monkeypatch.setenv("CADLESS_EXEC_TIMEOUT_SECS", "120")
    monkeypatch.setattr(service, "_stopped", None)
    return root


def _wired(kit: dict) -> dict:
    """``kit`` as a request carries it: each solid's bytes in base64."""
    return {**kit, "solids": [base64.b64encode(data).decode("ascii") for data in kit["solids"]]}


def _sent(*named):
    """The kit of a build whose result is these solids, each named and where it is."""
    solids = []
    for name, solid in named:
        own = Solid(solid.wrapped)
        own.label = name
        solids.append(own)
    result = solids[0] if len(solids) == 1 else Compound(children=solids)
    return _wired(encode_kit(build_tree(result)))


#: Where a part places its solid when it places it where it is.
_HERE = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def _bytes_as(name: str, data: bytes) -> dict:
    """A kit of one part placing whatever ``data`` holds, as no encoder would write it."""
    part = {"name": name, "path": [], "group_ids": [], "solid": 0, "location": _HERE}
    return _wired({"name": "", "solids": [data], "parts": [part]})


_BASE = Box(2, 2, 2).solids()[0]
_LID = (Pos(1, 0, 0) * Box(2, 3, 4)).solids()[0]


def _overlapping():
    return _sent(("base", _BASE), ("lid", _LID))


def _measure(staging, **body):
    with TestClient(service.app) as client:
        return client.post("/measure", json={"export_dir": str(open_run(staging)), **body})


def _stl_bounds(path: Path) -> list[float]:
    """The corners of a binary STL's mesh, as ``[x0, y0, z0, x1, y1, z1]``."""
    data = path.read_bytes()
    (count,) = np.frombuffer(data, dtype="<u4", count=1, offset=80)
    triangles = np.frombuffer(
        data,
        dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
        count=count,
        offset=84,
    )
    points = triangles["v"].reshape(-1, 3)
    return [*points.min(axis=0).tolist(), *points.max(axis=0).tolist()]


@measures
def test_solids_declared_clear_are_measured_with_the_overlap_they_have(staging):
    # The order is the certificate's: it says what is checked, never what holds.
    reply = _measure(staging, **_overlapping(), check={"order": [0, 1]})

    assert reply.status_code == 200
    result = reply.json()
    assert result["ok"], result["error"]
    assert result["assembly"]["overlaps"], "the overlap the solids have is not in the verdict"
    assert result["assembly"]["declared"]["outcome"] == "blocked"


@measures
def test_a_measurement_leaves_its_solids_soundness_unread(staging):
    # Its solids were read back already, held to that test: the kernel's
    # checker is not run on them again for a reading no measurement uses.
    result = _measure(staging, **_overlapping()).json()

    assert result["ok"], result["error"]
    assert result["valid"] is None


@measures
def test_a_measurement_of_several_parts_keeps_no_part_solid(staging):
    # Its solids are stored already: a measurement is no build to store again.
    run = open_run(staging)
    with TestClient(service.app) as client:
        result = client.post("/measure", json={"export_dir": str(run), **_overlapping()}).json()

    assert result["ok"], result["error"]
    assert list(run.glob("solid_*.brep")) == []
    assert not (run / "kit.json").exists()


@measures
def test_what_is_reported_in_the_build_s_units_is_reported_in_them_again(staging):
    # The solids arrive in millimetres; a build authored at ten to the
    # millimetre reports its overlaps in its own units, and so does this.
    mm = _measure(staging, **_overlapping(), scale=1.0).json()
    its = _measure(staging, **_overlapping(), scale=10.0).json()
    in_mm, in_its_units = mm["assembly"], its["assembly"]

    assert its["bbox"] == pytest.approx([side / 10 for side in mm["bbox"]])
    assert its["volume"] == pytest.approx(mm["volume"] / 1000)
    assert in_mm["overlap_boxes"]
    # Each is ``[i, j, x0, y0, z0, x1, y1, z1]``: the pair, then the corners.
    assert [box[:2] for box in in_its_units["overlap_boxes"]] == [
        box[:2] for box in in_mm["overlap_boxes"]
    ]
    assert [c for box in in_its_units["overlap_boxes"] for c in box[2:]] == pytest.approx(
        [c / 10 for box in in_mm["overlap_boxes"] for c in box[2:]]
    )


@measures
def test_the_files_written_are_of_the_solids_measured(staging):
    reply = _measure(staging, **_overlapping(), kinds=["stl"])

    result = reply.json()
    assert result["ok"], result["error"]
    assert result["glb_path"] is None, "a kind not asked for was written"
    written = sorted(Path(result["stl_path"]).parent.glob("model_p*.stl"))
    assert [path.name for path in written] == ["model_p0.stl", "model_p1.stl"]
    measured = result["assembly"]["part_bboxes"]
    for path, solid, size in zip(written, (_BASE, _LID), measured, strict=True):
        bounds = _stl_bounds(path)
        box = solid.bounding_box()
        # The mesh is of the solid sent, where it was sent, and of the size the
        # verdict gives that part.
        assert bounds == pytest.approx([*box.min, *box.max], abs=1e-3)
        assert [
            bounds[3] - bounds[0],
            bounds[4] - bounds[1],
            bounds[5] - bounds[2],
        ] == pytest.approx(size, abs=1e-3)


@measures
def test_each_part_keeps_the_name_it_was_sent_with(staging):
    result = _measure(staging, **_overlapping(), kinds=["stl"]).json()

    assert [part["name"] for part in result["parts"]] == ["base", "lid"]


#: A build with groups, colours, and one solid placed four times. The two axles
#: share a label and are two groups all the same.
_CAR = """
from build123d import *
wheel = Cylinder(1, 0.5, rotation=(90, 0, 0))
body = Pos(0, 0, 1) * Box(6, 3, 1)
body.label = "body"
body.color = Color(0.8, 0.1, 0.1, 1)
wheels = []
for x, y in [(-2, -2), (2, -2), (-2, 2), (2, 2)]:
    placed = Pos(x, y, 0) * wheel
    placed.label = "wheel"
    placed.color = Color(0.1, 0.1, 0.1, 1)
    wheels.append(placed)
front = Compound(children=wheels[:2], label="axle")
rear = Compound(children=wheels[2:], label="axle")
result = Compound(children=[body, front, rear], label="car")
"""

#: The car with its axles in a chassis beside a seat: each wheel is under a
#: group under a group.
_DEEP_CAR = _CAR.replace(
    'result = Compound(children=[body, front, rear], label="car")',
    'chassis = Compound(children=[body, front, rear], label="chassis")\n'
    "seat = Pos(0, 0, 2.5) * Box(1, 1, 1)\n"
    'seat.label = "seat"\n'
    'result = Compound(children=[seat, chassis], label="car")',
)

#: Each car's volume from the sizes its script gives its parts: the body, the
#: wheel placed four times, and the seat of the deeper one.
_EVERY_PART = {
    _CAR: 6 * 3 * 1 + 4 * (math.pi * 1**2 * 0.5),
    _DEEP_CAR: 1**3 + 6 * 3 * 1 + 4 * (math.pi * 1**2 * 0.5),
}

#: Two parts under no group that overlap.
_OVERLAPPING = """
from build123d import *
base = Box(2, 2, 2)
base.label = "base"
lid = Pos(1, 0, 0) * Box(2, 3, 4)
lid.label = "lid"
result = Compound(children=[base, lid])
"""


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A script built as any build is, at the scale asked, once per script and scale."""
    made = {}

    def build(script: str, scale: float = 1.0):
        if (script, scale) not in made:
            made[script, scale] = run_code(
                script,
                export_dir=str(tmp_path_factory.mktemp("build")),
                export_scale=scale,
                config=Settings(worker_url="", exec_timeout_secs=120),
            )
            assert made[script, scale].ok, made[script, scale].error
        return made[script, scale]

    return build


def _kit_of(script: str, scale: float = 1.0) -> dict:
    """A script's kit, from the script read in this process as its build read it."""
    namespace: dict = {}
    exec(script, namespace)  # noqa: S102 - this test's own script
    return _wired(encode_kit(build_tree(namespace["result"], scale)))


#: A build of one solid, named and coloured: its result is the solid itself.
_BRICK = """
from build123d import *
result = Box(4, 2, 1)
result.label = "brick"
result.color = Color(0.2, 0.4, 0.9, 1)
"""


@pytest.mark.parametrize("script", [_CAR, _BRICK], ids=["car", "brick"])
@measures
def test_a_kit_measured_again_has_the_build_s_names_groups_and_colours(staging, built, script):
    measured = _measure(staging, **_kit_of(script)).json()

    assert measured["ok"], measured["error"]
    # A measurement keeps no solid of its own, so its parts say nothing of one;
    # the build's say where each places its kept solid as well.
    named = [{k: p[k] for k in ("index", "name", "path", "color")} for p in built(script).parts]
    assert measured["parts"] == named


#: A build of one solid, unnamed: the build most scripts are.
_BOX = """
from build123d import *
result = Box(1, 2, 3)
"""


@pytest.mark.parametrize("script", [_BOX, _BRICK], ids=["unnamed", "named"])
@measures
def test_a_build_of_one_solid_measured_again_writes_the_build_s_nodes_and_products(
    staging, built, script
):
    # One part's kit could stand for a bare root holding it too, whose files
    # have a node and a product more.
    measured = _measure(staging, **_kit_of(script)).json()
    build = built(script)

    assert measured["ok"], measured["error"]
    assert _node_names(measured["glb_path"]) == _node_names(build.glb_path)
    assert _products(measured["step_path"]) == _products(build.step_path)


def _products(step: str) -> list[str]:
    """The names of a STEP file's products, in order."""
    return re.findall(r"PRODUCT\('([^']*)'", Path(step).read_text())


@measures
def test_a_kit_measured_again_writes_the_build_s_groups(staging, built):
    # A part's groups are not among what is reported of it: they are seen in
    # the whole assembly file, one node each, the two axles two all the same.
    measured = _measure(staging, **_kit_of(_CAR)).json()

    assert measured["ok"], measured["error"]
    assert _node_names(measured["assembly_glb_path"]).count("axle") == 2
    assert _node_names(measured["assembly_glb_path"]) == _node_names(built(_CAR).assembly_glb_path)


def _node_names(glb: str) -> list[str]:
    """The names of a binary glTF file's nodes, in order."""
    data = Path(glb).read_bytes()
    length = int.from_bytes(data[12:16], "little")
    return [node.get("name", "") for node in json.loads(data[20 : 20 + length])["nodes"]]


@measures
def test_a_kit_measured_again_writes_the_solid_its_parts_share_once(staging, built):
    measured = _measure(staging, **_kit_of(_CAR)).json()

    assert measured["ok"], measured["error"]
    again = Path(measured["assembly_glb_path"]).stat().st_size
    assert again <= Path(built(_CAR).assembly_glb_path).stat().st_size


@measures
def test_a_volume_measured_again_is_the_build_s_to_a_millionth(staging, built):
    # The kit is in millimetres and the volume reported is in the build's units:
    # what is divided by the scale cubed is held to the same tolerance. The kit
    # puts the parts under their groups otherwise than the script did.
    measured = _measure(staging, **_kit_of(_DEEP_CAR, 10.0), scale=10.0, kinds=["step"])

    assert measured.json()["ok"], measured.json()["error"]
    assert measured.json()["volume"] == pytest.approx(built(_DEEP_CAR, 10.0).volume, rel=1e-6)


@pytest.mark.parametrize("script", [_CAR, _DEEP_CAR], ids=["groups", "groups-in-groups"])
def test_a_build_s_volume_is_every_part_s(built, script):
    assert built(script).volume == pytest.approx(_EVERY_PART[script], rel=1e-6)


@pytest.mark.parametrize("script", [_CAR, _DEEP_CAR], ids=["groups", "groups-in-groups"])
@measures
def test_a_volume_measured_again_is_every_part_s(staging, script):
    measured = _measure(staging, **_kit_of(script), kinds=["step"]).json()

    assert measured["ok"], measured["error"]
    assert measured["volume"] == pytest.approx(_EVERY_PART[script], rel=1e-6)


def test_parts_under_no_group_count_each_whole_where_they_overlap(built):
    # What a build of parts side by side has always reported: each part's own
    # volume, the space two of them share counted in both, not the space they
    # fill together.
    assert built(_OVERLAPPING).volume == pytest.approx(2 * 2 * 2 + 2 * 3 * 4, rel=1e-9)


def test_a_solid_listed_twice_counts_once_as_its_kit_carries_it(built):
    # Volume and parts are read from the one list of solids, so a script that
    # puts the same solid in twice reports what its parts and kit hold.
    twice = "from build123d import *\nbox = Box(1, 2, 3)\nresult = Compound([box, box])\n"

    assert built(twice).volume == pytest.approx(6.0, rel=1e-9)


@pytest.mark.parametrize(
    "shells",
    ["Shell(Box(1, 2, 3).faces())", "Compound([Shell(Box(1, 2, 3).faces())])"],
    ids=["bare", "in a compound"],
)
def test_a_build_of_closed_shells_alone_is_refused_as_no_solid(shells):
    # A kit carries solids alone, so no measurement made again could give a
    # shell's volume back: a build of nothing else is refused as the
    # measurement would refuse it.
    res = run_code(f"from build123d import *\nresult = {shells}\n", config=Settings(worker_url=""))

    assert not res.ok
    assert res.error.startswith("degenerate solid"), res.error


#: A closed shell two groups down, beside a box: the kit carries the box alone.
_SHELL_BESIDE = """
from build123d import *
shell = Shell(Box(1, 2, 3).faces())
box = Pos(5, 0, 0) * Box(1, 1, 1)
inner = Compound(children=[Compound([shell])])
result = Compound(children=[box, Compound(children=[inner])])
"""


@measures
def test_a_build_holding_a_closed_shell_measures_again_as_it_built(staging, built):
    measured = _measure(staging, **_kit_of(_SHELL_BESIDE), kinds=["step"]).json()

    assert measured["ok"], measured["error"]
    assert measured["volume"] == pytest.approx(built(_SHELL_BESIDE).volume, rel=1e-6)


def test_a_request_that_does_not_read_is_refused_without_what_it_sent(staging):
    with TestClient(service.app) as client:
        reply = client.post("/measure", json={"solids": "x" * 5_000_000, "parts": []})

    assert reply.status_code == 422
    assert len(reply.content) < 64 * 1024, "the refusal repeats what was sent"
    assert reply.json()["detail"][0]["loc"] == ["body", "solids"]


def test_a_list_longer_than_a_build_s_is_refused_in_one_error(staging):
    # Read entry by entry, each would be an error of its own, all held at once
    # in a process with no limit but the container's.
    part = {"name": "base", "solid": 0, "location": ["x"] * 100_000}
    with TestClient(service.app) as client:
        reply = client.post("/measure", json={"solids": [], "parts": [part]})

    assert reply.status_code == 422
    assert [error["loc"] for error in reply.json()["detail"]] == [["body", "parts", 0, "location"]]


@measures
def test_bytes_that_are_no_solid_are_refused(staging):
    result = _measure(staging, **_bytes_as("base", b"not a solid")).json()

    assert not result["ok"] and "base: the bytes are not a solid's" in result["error"]


def _open_box():
    """A box with its top left off: the kernel still gives it a volume."""
    return Solid(Shell(Box(2, 2, 2).faces()[:5]))


def _inside_out_box():
    """A box with one face turned inside out: closed, every edge between two faces."""
    from OCP.BRep import BRep_Builder
    from OCP.TopoDS import TopoDS_Shell, TopoDS_Solid

    faces = [face.wrapped for face in Box(2, 2, 2).faces()]
    builder = BRep_Builder()
    shell, solid = TopoDS_Shell(), TopoDS_Solid()
    builder.MakeShell(shell)
    for face in [faces[0].Reversed(), *faces[1:]]:
        builder.Add(shell, face)
    builder.MakeSolid(solid)
    builder.Add(solid, shell)
    return Solid(solid)


@pytest.mark.parametrize("made", [_open_box, _inside_out_box], ids=["open", "inside-out"])
@measures
def test_a_solid_that_is_not_closed_and_valid_is_refused(staging, made):
    result = _measure(staging, **_sent(("base", _BASE), ("lid", made()))).json()

    assert not result["ok"]
    assert "lid: not a valid closed solid" in result["error"]


def test_a_build_of_a_solid_with_a_face_missing_reports_it_as_built():
    # The refusal is the measurement's own: a build keeps the verdict it always gave.
    res = run_code(
        "from build123d import *\nresult = Solid(Shell(Box(2, 2, 2).faces()[:5]))\n",
        config=Settings(worker_url=""),
    )

    assert res.ok, res.error
    assert res.manifold is False


@measures
def test_bytes_of_no_shape_at_all_are_refused(staging):
    # The kernel reads them without complaint, and would crash on the shape it
    # gives back: through the route, so a crash is a failed answer, not this run.
    import io

    from OCP.BinTools import BinTools
    from OCP.TopoDS import TopoDS_Shape

    stream = io.BytesIO()
    BinTools.Write_s(TopoDS_Shape(), stream)
    result = _measure(staging, **_bytes_as("base", stream.getvalue())).json()

    assert not result["ok"] and "nothing was read" in result["error"]


@measures
def test_a_worker_named_in_the_worker_s_own_settings_does_not_stop_a_measurement(
    staging, monkeypatch
):
    # The worker runs every job locally whatever its settings name, as a
    # shared environment file may name one.
    import cadless.worker as worker

    monkeypatch.setattr(worker.settings, "worker_url", "unix:/run/cadless-worker/worker.sock")

    result = _measure(staging, **_overlapping()).json()

    assert result["ok"], result["error"]


def test_a_measurement_is_not_made_while_a_build_is_running(staging):
    assert service._ONE_BUILD.acquire(blocking=False)
    try:
        reply = _measure(staging, **_overlapping())
    finally:
        service._ONE_BUILD.release()

    assert reply.status_code == 503
    assert "another build" in reply.json()["detail"]


@measures
def test_the_measuring_child_runs_no_script(tmp_path):
    parts = tmp_path / "kit.json"
    parts.write_text(json.dumps(_overlapping()))
    probe = (
        "import sys\n"
        "from cadless import _worker_child as child\n"
        f"code = child.main(['child', child.MEASURE, {str(parts)!r}, '', '1.0', '{2**29}', '', '60'])\n"
        "print('RAN-SCRIPTS', 'cadless.script_runtime' in sys.modules, code)\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONHASHSEED": "0"},
        cwd=Path(__file__).resolve().parents[1],
    )

    assert "RAN-SCRIPTS False 0" in run.stdout, run.stdout + run.stderr


def _run_python(probe: str, env: dict[str, str] | None = None) -> str:
    run = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


# A probe's own count of its threads, as /proc reports it.
_THREADS = (
    "from pathlib import Path\n"
    "def threads():\n"
    "    status = Path('/proc/self/status').read_text().splitlines()\n"
    "    return next(int(l.split()[1]) for l in status if l.startswith('Threads:'))\n"
)

# The linear algebra starts a thread for each processor the process may run
# on, so on one there is nothing to hold, and the count is read from /proc.
_HOLDS_THREADS = pytest.mark.skipif(
    sys.platform != "linux" or len(os.sched_getaffinity(0)) < 2,
    reason="counts threads under /proc, and needs more than one processor to hold",
)


def _unheld() -> dict[str, str]:
    """This environment without the variables that hold the linear algebra's threads."""
    unset = {"OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"}
    return {name: value for name, value in os.environ.items() if name not in unset}


@measures
def test_a_solid_whose_bytes_ask_for_more_memory_than_measuring_has_is_refused_within_it():
    # A count inside an entry, which no count of sections can see past, asks
    # the kernel for 1.5 GB of nodes; it makes room for them before it reads one.
    data = encode(Box(1, 2, 3).solids()[0])
    nodes = (2**26).to_bytes(4, "little")
    inflated = re.sub(rb"Polygon3D \d+\n", b"Polygon3D 1\n" + nodes + b"\x00", data, count=1)
    kit = _bytes_as("base", inflated)
    budget = 256 * 1024 * 1024
    probe = (
        "import json, resource\n"
        "from cadless.config import Settings\n"
        "from cadless.worker import measure_locally\n"
        f"cfg = Settings(worker_url='', worker_measure_memory_bytes={budget})\n"
        f"res = measure_locally(json.loads({json.dumps(kit)!r}), export_dir=None, scale=1.0,\n"
        "                      check=None, kinds=None, config=cfg)\n"
        "print('PEAK', resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss, res.error)\n"
    )

    peak_kib, error = _run_python(probe).split("PEAK ")[1].split(maxsplit=1)

    # Past its limit the kernel either says it wants more memory or ends on a
    # crash's signal, which is then read as possibly the limit.
    assert "memory limit" in error or "more memory" in error, error
    assert int(peak_kib) * 1024 < 2**26 * 24 * 3 // 4, "the kernel took what the bytes asked"


def test_a_build_runs_with_no_limit_on_its_memory_but_the_container_s(tmp_path):
    import resource

    code = tmp_path / "build.py"
    code.write_text("from build123d import *\nresult = Box(1, 1, 1)\n")
    probe = (
        "import resource\n"
        "from cadless import _worker_child as child\n"
        f"child.main(['child', {str(code)!r}, '', '1.0', '', '60'])\n"
        "print('LIMIT', resource.getrlimit(resource.RLIMIT_DATA)[0])\n"
    )

    limit = int(_run_python(probe).split("LIMIT ")[1].split()[0])

    # Whatever this runner was started with, the build left it as it was.
    assert limit == resource.getrlimit(resource.RLIMIT_DATA)[0]


@measures
def test_a_measurement_starts_the_kernel_s_threads_before_it_is_held_to_its_memory(tmp_path):
    # Started under the limit, their stacks come out of the budget, one per
    # processor: a machine of many would have nothing left to measure with. The
    # pool is made as large as such a machine's, so this runner stands for one,
    # and the part measured has edges enough to ask for every thread of it.
    plate = Box(40, 40, 2)
    for x in range(8):
        for y in range(5):
            plate -= Pos(-15 + 4 * x, -10 + 5 * y, 0) * Cylinder(1, 3)
    kit = tmp_path / "kit.json"
    kit.write_text(json.dumps(_wired(encode_kit(build_tree(plate)))))
    probe = _THREADS + (
        "from OCP.OSD import OSD_ThreadPool\n"
        "OSD_ThreadPool.DefaultPool_s(32)\n"
        "from cadless import _worker_child as child\n"
        "seen = []\n"
        "limit = child._limit_memory\n"
        "child._limit_memory = lambda budget: (seen.append(threads()), limit(budget))\n"
        f"child.main(['child', child.MEASURE, {str(kit)!r}, {str(tmp_path / 'out')!r}, '1.0',\n"
        "            str(2**29), '', '120'])\n"
        "print('THREADS', seen[0], threads())\n"
    )
    (tmp_path / "out").mkdir()

    at_the_limit, after = _run_python(probe).split("THREADS ")[1].split()

    assert int(after) == int(at_the_limit)


@measures
def test_a_measurement_s_limit_narrows_one_already_set_and_writes_no_core():
    probe = (
        "import resource\n"
        "from cadless import _worker_child as child\n"
        "soft, hard = resource.getrlimit(resource.RLIMIT_DATA)\n"
        "lower = 64 * 2**20 + int(next(l.split()[1] for l in open('/proc/self/status')\n"
        "                              if l.startswith('VmData:'))) * 1024\n"
        "resource.setrlimit(resource.RLIMIT_DATA, (lower, hard))\n"
        "child._limit_memory(2**30)\n"
        "print('LIMITS', lower, resource.getrlimit(resource.RLIMIT_DATA)[0],\n"
        "      *resource.getrlimit(resource.RLIMIT_CORE))\n"
    )

    lower, soft, *core = map(int, _run_python(probe).split("LIMITS ")[1].split())

    assert soft == lower
    assert core == [0, 0]


@measures
def test_a_measurement_runs_as_many_threads_as_the_processors_it_is_given(tmp_path):
    # Each thread's work takes memory of its own: a pool sized to the whole
    # machine would ask more of the budget the more processors it has.
    kit = tmp_path / "kit.json"
    kit.write_text(json.dumps(_wired(encode_kit(build_tree(Box(1, 1, 1))))))
    probe = (
        "from OCP.OSD import OSD_ThreadPool\n"
        "from cadless import _worker_child as child\n"
        "child._processors = lambda: 3\n"
        f"child.main(['child', child.MEASURE, {str(kit)!r}, '', '1.0', str(2**29), '', '120'])\n"
        "print('POOL', OSD_ThreadPool.DefaultPool_s().NbThreads())\n"
    )

    assert _run_python(probe).split("POOL ")[1].split()[0] == "3"


@measures
@_HOLDS_THREADS
def test_a_measurement_given_one_processor_holds_one_thread_when_it_is_limited(tmp_path):
    # The linear algebra the kernel's Python loads starts threads of its own,
    # one for each processor the process may run on, unless the environment
    # says otherwise: here it says nothing.
    kit = tmp_path / "kit.json"
    kit.write_text(json.dumps(_wired(encode_kit(build_tree(Box(1, 1, 1))))))
    probe = _THREADS + (
        "from cadless import _worker_child as child\n"
        "child._processors = lambda: 1\n"
        "seen = []\n"
        "limit = child._limit_memory\n"
        "child._limit_memory = lambda budget: (seen.append(threads()), limit(budget))\n"
        f"child.main(['child', child.MEASURE, {str(kit)!r}, '', '1.0', str(2**29), '120'])\n"
        "print('THREADS', seen[0])\n"
    )

    assert _run_python(probe, _unheld()).split("THREADS ")[1].split()[0] == "1"


@_HOLDS_THREADS
def test_a_build_child_holds_its_linear_algebra_to_one_thread(tmp_path):
    # As for a measurement: a build does not ask enough of the linear algebra
    # to use the pools it would start, a thread for each processor it may run on.
    code = tmp_path / "model.py"
    code.write_text("from build123d import *\nresult = Box(1, 1, 1)\n")
    probe = _THREADS + (
        "from cadless import _worker_child as child\n"
        "seen = []\n"
        "finish = child._finish\n"
        "child._finish = lambda result, **asked: (seen.append(threads()), finish(result, **asked))[1]\n"
        f"child.main(['child', {str(code)!r}])\n"
        "print('THREADS', seen[0])\n"
    )

    assert _run_python(probe, _unheld()).split("THREADS ")[1].split()[0] == "1"


@pytest.mark.parametrize(
    ("quota", "given"),
    [("150000 100000", 2), ("max 100000", 8), (None, 8)],
    ids=["a quota of one and a half", "no quota", "no cgroup of its own"],
)
def test_the_processors_a_measurement_is_given_are_held_to_its_quota(
    monkeypatch, tmp_path, quota, given
):
    from cadless import _worker_child as child

    monkeypatch.setattr(child.os, "sched_getaffinity", lambda _pid: set(range(8)), raising=False)
    quota_file = tmp_path / "cpu.max"
    if quota is not None:
        quota_file.write_text(quota + "\n")

    assert child._processors(str(quota_file)) == given


@pytest.mark.parametrize(
    ("counted", "given"), [(6, 6), (None, 1)], ids=["the machine's", "none counted"]
)
def test_where_no_processors_are_named_to_it_a_measurement_counts_the_machine_s(
    monkeypatch, tmp_path, counted, given
):
    # Only Linux names the processors a process may run on.
    from cadless import _worker_child as child

    monkeypatch.delattr(child.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(child.os, "cpu_count", lambda: counted)

    assert child._processors(str(tmp_path / "cpu.max")) == given


@measures
def test_a_check_that_needs_more_memory_than_measuring_has_is_refused_saying_so(tmp_path):
    kit = tmp_path / "kit.json"
    kit.write_text(json.dumps(_wired(encode_kit(build_tree(Box(1, 1, 1))))))
    check = tmp_path / "check.json"
    check.write_text("[" + "0," * 20_000_000 + "0]")
    probe = (
        "from cadless import _worker_child as child\n"
        f"child.main(['child', child.MEASURE, {str(kit)!r}, '', '1.0', str(64 * 2**20), '', '120',\n"
        f"            {str(check)!r}, ''])\n"
    )

    assert "the check asked needs more memory than a measurement has" in _run_python(probe)


def test_solids_past_the_cap_are_refused_before_anything_is_sent(monkeypatch):
    import urllib.request

    asked = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: asked.append(a))
    cfg = Settings(worker_url="http://worker:9000", worker_measure_max_bytes=100)

    res = measure_solids(encode_kit(build_tree(Box(1, 1, 1))), config=cfg)

    assert not res.ok and "past the cap of 100" in res.error
    assert asked == []


def _served(body: bytes, *, declared: int, piece: int) -> tuple[list[dict], int]:
    """The app's reply to ``body`` arriving ``piece`` bytes at a time, as a server hands it on.

    With how many pieces were read: ``declared`` is the length the request
    states, whatever the body holds.
    """
    import asyncio

    pieces = [body[at : at + piece] for at in range(0, len(body), piece)] or [b""]
    read, replies = [], []

    async def receive():
        if len(read) == len(pieces):
            return {"type": "http.disconnect"}
        read.append(1)
        return {
            "type": "http.request",
            "body": pieces[len(read) - 1],
            "more_body": len(read) < len(pieces),
        }

    async def send(message):
        replies.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/measure",
        "raw_path": b"/measure",
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"content-length", str(declared).encode()),
            (b"content-type", b"application/json"),
        ],
        "client": ("worker", 0),
        "server": ("worker", 9000),
    }
    asyncio.run(service.app(scope, receive, send))
    return replies, len(read)


def test_a_body_past_the_cap_is_refused_whatever_length_it_declares(monkeypatch):
    # A server may read a chunked body however short a length is declared
    # beside it, so what counts is what is read.
    monkeypatch.setenv("CADLESS_WORKER_MEASURE_MAX_BYTES", "100")

    replies, read = _served(b"A" * (8 * 1024 * 1024), declared=12, piece=65536)

    assert replies[0]["status"] == 413
    assert read <= 32, "the body was read past the cap"


def test_a_length_declared_past_the_cap_is_refused_with_nothing_read(monkeypatch):
    monkeypatch.setenv("CADLESS_WORKER_MEASURE_MAX_BYTES", "100")

    replies, read = _served(b"A" * 4096, declared=4 * 1024 * 1024, piece=4096)

    assert replies[0]["status"] == 413
    assert read == 0


@measures
def test_a_body_that_arrives_in_pieces_is_measured_whole(staging):
    # A server hands a body of any size on in pieces; the route must see them
    # all, in order, as one.
    body = json.dumps({"export_dir": str(open_run(staging)), **_overlapping()}).encode()

    replies, read = _served(body, declared=len(body), piece=1024)

    assert read > 1
    assert replies[0]["status"] == 200
    answer = json.loads(b"".join(m.get("body", b"") for m in replies[1:]))
    assert answer["ok"], answer["error"]


def test_the_worker_s_runner_will_not_measure_where_a_worker_is_named(monkeypatch):
    # Where a worker is named this is the API, which never measures (rule 3).
    import cadless.worker as worker

    named = Settings(worker_url="unix:/run/cadless-worker/worker.sock")

    with pytest.raises(RuntimeError, match="measure_solids"):
        worker.measure_locally({}, export_dir=None, scale=1.0, check=None, kinds=None, config=named)


def test_with_no_worker_a_stored_solid_is_not_measured_beside_the_api():
    res = measure_solids(encode_kit(build_tree(Box(1, 1, 1))), config=Settings(worker_url=""))

    assert not res.ok and res.unavailable


# --- a stored solid's meshes, at three levels ----------------------------------


def _one_curved():
    return _sent(("solid", Cylinder(5, 20).solids()[0]))


@measures
def test_a_solid_measured_for_the_store_is_written_at_three_levels(staging):
    result = _measure(staging, **_one_curved(), kinds=["glb"], levels=True).json()

    assert result["ok"], result["error"]
    run = Path(result["glb_path"]).parent
    assert [level["file"] for level in result["levels"]] == ["model.glb", "lod1.glb", "lod2.glb"]
    assert all((run / level["file"]).is_file() for level in result["levels"])
    assert result["levels"][1]["triangles"] < result["levels"][0]["triangles"]


@measures
def test_a_measurement_not_asked_for_levels_writes_none(staging):
    result = _measure(staging, **_one_curved(), kinds=["glb"]).json()

    assert result["ok"], result["error"]
    assert result["levels"] is None
    assert not list(Path(result["glb_path"]).parent.glob("lod*.glb"))


@measures
def test_a_level_an_earlier_run_left_is_cleared(tmp_path):
    # The worker's service takes only an empty directory; the runner beneath it
    # writes wherever it is pointed, as a build run beside its caller does.
    from cadless.worker import measure_locally

    (tmp_path / "lod1.glb").write_bytes(b"an earlier run's")

    result = measure_locally(
        _one_curved(),
        export_dir=str(tmp_path),
        scale=1.0,
        check=None,
        kinds=["glb"],
        config=Settings(worker_url="", exec_timeout_secs=120),
    )

    assert result.ok, result.error
    assert not (tmp_path / "lod1.glb").exists()


_NOT_ONE_PART = "levels are made of one part's solid, not of a build"
_NO_GLB = "levels are written beside a glb, and none is written"


@pytest.mark.parametrize(
    ("asked", "refused"),
    [
        ({**_overlapping(), "kinds": ["glb"]}, _NOT_ONE_PART),
        ({**_sent(("solid", _BASE)), "kinds": ["stl"]}, _NO_GLB),
        ({**_sent(("solid", _BASE)), "kinds": ["glb"], "export_dir": None}, _NO_GLB),
    ],
    ids=["two-parts", "no-glb", "no-export-dir"],
)
@measures
def test_levels_are_made_only_of_one_solid_written_as_a_glb(staging, asked, refused):
    # Refused as asked, before anything is decoded or written: not left to fail
    # later for want of the one glb the levels are cut beside.
    run = open_run(staging)

    result = _measure(staging, **{"export_dir": str(run), **asked}, levels=True).json()

    assert (result["ok"], result["error"]) == (False, refused)
    assert list(run.iterdir()) == []


@measures
def test_the_measuring_child_refuses_a_scale_past_the_largest_any_unit_has(tmp_path):
    from cadless.worker import measure_locally

    result = measure_locally(
        _one_curved(),
        export_dir=str(tmp_path),
        scale=1.0,
        check=None,
        kinds=["glb"],
        config=Settings(worker_url="", exec_timeout_secs=120),
        export_scale=1000.5,
    )

    assert not result.ok
    assert "at most 1000" in result.error


def test_the_childs_largest_scale_is_the_largest_unit_the_catalog_has():
    # Policy lock: the child cannot import the units table (it imports only what
    # its runtime key covers), so its bound is written out; a unit added past it
    # would have its builds refused at measurement.
    from cadless._worker_child import MOST_EXPORT_SCALE
    from cadless.catalog.domains import MOST_MM_PER_UNIT

    assert MOST_EXPORT_SCALE == MOST_MM_PER_UNIT
