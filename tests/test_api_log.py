"""What the API's own log lines reach under the command it ships with.

Each case runs in a child process: logging is the whole process's, and pytest
puts handlers of its own on the root logger, which the app takes for an
operator's log config and steps aside for.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Set up as `uvicorn backend.main:app` is before it serves -- uvicorn's logging,
# then the app -- and run the app's start-up around a solid and a leaf the store
# refuses.
_PROBE = r"""
import asyncio
import logging
import os
import sys
from pathlib import Path

import uvicorn

mode, alone = sys.argv[1], Path(sys.argv[2])
own_config = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"err": {"class": "logging.StreamHandler", "stream": "ext://sys.stderr"}},
    "root": {"level": "WARNING", "handlers": ["err"]},
}
config = uvicorn.Config("backend.main:app", **({"log_config": own_config} if mode == "own" else {}))
config.load()

import backend.main
import cadless.closure as closure
from backend.app import create_app
from backend.version_solid import _stored
from cadless.solid_store import SolidRefused


class Refusing:
    async def keep_version_solid(self, *args, **kwargs):
        raise SolidRefused("the worker made no meshes of the solid")


async def refuse(*args, **kwargs):
    raise SolidRefused("the worker made no meshes of the solid")


closure.store_solid = refuse


async def go():
    if mode == "again":
        earlier = create_app()
        async with earlier.router.lifespan_context(earlier):
            pass
    app = backend.main.app
    async with app.router.lifespan_context(app):
        if mode == "later":
            logging.basicConfig()
        logging.getLogger("httpx").info("a library's own line")
        alone.mkdir()
        (alone / "solid.brep").write_bytes(b"a one-part build's solid")
        parent = os.open(alone.parent, os.O_RDONLY | os.O_DIRECTORY)
        await _stored(Refusing(), 7, (parent, alone.name, alone), "result = 1", None)
        built = alone.parent / "leaf.brep"
        built.write_bytes(b"a solid")
        leaf = closure.ResolvedLeaf("the-leaf-key", "leaf", "result = 1", {}, {})
        await closure._stored(None, None, built, leaf, None, {})


asyncio.run(go())
"""

_REFUSED = "version 7's solid was not stored: 'the worker made no meshes of the solid'"


def _run(tmp_path: Path, mode: str) -> str:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH")))),
        "CADLESS_DATA_DIR": str(tmp_path / "data"),
        "CADLESS_CATALOG_ROOT": str(tmp_path / "no-catalog"),
        "CADLESS_WORKER_URL": "",
        "CADLESS_SWEEP_ON_START": "report",
    }
    done = subprocess.run(
        [sys.executable, "-c", _PROBE, mode, str(tmp_path / "alone")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout + done.stderr


@pytest.fixture(scope="module")
def shipped(tmp_path_factory) -> str:
    return _run(tmp_path_factory.mktemp("shipped"), "shipped")


def test_a_refused_solid_is_in_the_output_of_the_shipped_command(shipped):
    assert _REFUSED in shipped


def test_a_refused_leaf_is_in_the_output_of_the_shipped_command(shipped):
    expected = "the leaf the-leaf-key was built but not stored: 'the worker made no meshes"
    assert expected in shipped


def test_what_the_start_up_reports_is_in_the_output_of_the_shipped_command(shipped):
    assert "artifact sweep: nothing unreferenced" in shipped


def test_a_library_s_own_info_lines_stay_out_of_the_shipped_command_s_output(shipped):
    # An HTTP client says every request it makes at INFO.
    assert "a library's own line" not in shipped


def test_a_log_config_of_the_operator_s_own_decides_what_prints(tmp_path):
    # It sets the root at WARNING, so the engine's INFO lines are not printed.
    assert _REFUSED not in _run(tmp_path, "own")


def test_a_second_start_of_the_app_in_one_process_prints_each_line_once(tmp_path):
    assert _run(tmp_path, "again").count(_REFUSED) == 1


def test_a_root_handler_set_up_after_the_start_prints_each_line_once(tmp_path):
    assert _run(tmp_path, "later").count(_REFUSED) == 1
