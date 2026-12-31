"""The worker names the toolchain it builds on, before any build, for the API to key with."""

from __future__ import annotations

import urllib.error

import pytest
from fastapi import FastAPI, Response
from fastapi.testclient import TestClient

from cadless import worker
from cadless.config import Settings
from cadless.item_key import HELPER_SOURCES, helpers_called, leaf_key, toolchain_identity
from cadless.solid_store import SolidRefused, SolidStore
from cadless.worker import ToolchainUnnamed, accepted_toolchain, named_toolchain
from tests.live_server import LiveServer
from worker import service

#: A toolchain in the form one is written in, that this process does not build on.
_ELSEWHERE = "build123d=build123d==0.0.1;ocp=cadquery-ocp==0.0.1;python=3.0;" + (
    f"platform=elsewhere-none;runtime={'0' * 64};helpers=-;fonts=" + "ef" * 32
)
_KEY = "a" * 64


def test_the_worker_names_the_toolchain_a_set_of_helpers_builds_on():
    (helper,) = HELPER_SOURCES

    with TestClient(service.app) as client:
        none = client.post("/toolchain", json={"helpers": []})
        one = client.post("/toolchain", json={"helpers": [helper]})

    release = worker.engine_release()
    assert none.status_code == 200
    assert none.json() == {"toolchain": toolchain_identity(), "release": release}
    assert one.status_code == 200
    assert one.json() == {"toolchain": toolchain_identity({helper}), "release": release}


def test_the_worker_refuses_to_name_a_toolchain_for_a_helper_it_does_not_hold():
    with TestClient(service.app) as client:
        reply = client.post("/toolchain", json={"helpers": ["no_such_helper"]})

    assert reply.status_code == 422


def _served(app):
    live = LiveServer(app).start()
    return live, Settings(worker_url=f"http://127.0.0.1:{live.port}")


def test_the_client_reads_the_toolchain_the_worker_names_not_its_own(monkeypatch):
    monkeypatch.setattr(service, "toolchain_identity", lambda helpers=(): _ELSEWHERE)
    live, cfg = _served(service.app)
    try:
        assert named_toolchain(frozenset(), cfg) == _ELSEWHERE
    finally:
        live.stop()


_BOX = "params = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"


def _store_for(cfg, tmp_path):
    cfg = cfg.model_copy(update={"data_dir": tmp_path / "data"})
    return SolidStore.for_settings(cfg)


def test_a_store_set_up_for_a_worker_keys_nothing_where_it_names_another_toolchain(
    monkeypatch, tmp_path
):
    # So no worker, of another tree or one that lies, chooses the key a solid is filed under.
    other = ";".join(["build123d=build123d==0.0.1", *toolchain_identity().split(";")[1:]])
    monkeypatch.setattr(service, "toolchain_identity", lambda helpers=(): other)
    live, cfg = _served(service.app)
    try:
        with pytest.raises(
            SolidRefused, match="another toolchain than this API's: build123d differs$"
        ):
            _store_for(cfg, tmp_path).key_of(_BOX, {"w": 1.0}, {"w": "float"})
    finally:
        live.stop()


#: A recipe calling an engine helper, which the toolchain it is keyed with names.
_JOINED = "params = {'x': 50.0}\na, b = split_and_join(part, plane, axis, params['x'])\n"


def test_a_store_set_up_for_a_worker_asks_it_for_the_helpers_a_recipe_calls(tmp_path):
    live, cfg = _served(service.app)
    try:
        key, toolchain = _store_for(cfg, tmp_path).key_of(_JOINED, {"x": 50.0}, {"x": "float"})
    finally:
        live.stop()

    assert toolchain == toolchain_identity(helpers_called(_JOINED)) != toolchain_identity()
    assert key == leaf_key(_JOINED, {"x": 50.0}, {"x": "float"}, toolchain)


@pytest.mark.parametrize(
    "release", [None, "0.0.0+another"], ids=["an earlier worker, naming none", "another"]
)
def test_a_store_set_up_for_a_worker_of_another_engine_release_keys_nothing(
    monkeypatch, tmp_path, release
):
    # It names this API's toolchain: no key holds how a worker carries a solid,
    # so only one release's worker is believed to carry it as this API expects.
    monkeypatch.setattr(service, "engine_release", lambda: release)
    live, cfg = _served(service.app)
    try:
        with pytest.raises(SolidRefused, match="another engine release than this API's$"):
            _store_for(cfg, tmp_path).key_of(_BOX, {"w": 1.0}, {"w": "float"})
    finally:
        live.stop()


def test_a_store_whose_worker_names_no_toolchain_keys_nothing(tmp_path):
    live, cfg = _served(FastAPI())
    try:
        with pytest.raises(SolidRefused):
            _store_for(cfg, tmp_path).key_of(_BOX, {"w": 1.0}, {"w": "float"})
    finally:
        live.stop()


def _answering(body):
    app = FastAPI()

    @app.post("/toolchain")
    def toolchain():
        return body

    return app


@pytest.mark.parametrize(
    "app",
    [
        pytest.param(FastAPI(), id="a worker of an earlier release, with no such route"),
        pytest.param(_answering({"toolchain": "not one"}), id="a reply naming no toolchain"),
        pytest.param(_answering(["not", "a", "reply"]), id="a reply that is not one"),
        pytest.param(
            _answering({"toolchain": toolchain_identity(), "pad": "x" * 5000}),
            id="a reply past what is read of it",
        ),
    ],
)
def test_a_worker_that_names_no_toolchain_is_refused(app):
    live, cfg = _served(app)
    try:
        with pytest.raises(ToolchainUnnamed):
            named_toolchain(frozenset(), cfg)
    finally:
        live.stop()


def test_an_address_no_request_can_be_made_to_names_no_toolchain():
    with pytest.raises(ToolchainUnnamed):
        named_toolchain(frozenset(), Settings(worker_url="localhost/nowhere"))


def test_what_a_refusing_worker_says_is_not_passed_on(monkeypatch):
    def refusing(req, *args):
        raise urllib.error.HTTPError(req.full_url, 500, "x" * 5000, {}, None)

    monkeypatch.setattr(worker, "_send", refusing)

    with pytest.raises(ToolchainUnnamed) as unnamed:
        named_toolchain(frozenset(), Settings(worker_url="http://worker:9000"))

    assert str(unnamed.value) == "the worker did not name its toolchain: HTTP 500"


def test_what_a_worker_answers_in_bytes_no_text_reads_as_is_cut_short():
    # A reply that is not UTF-8 fails to decode, and the error names its bytes.
    app = FastAPI()

    @app.post("/toolchain")
    def toolchain():
        return Response(content=b"\xff" * 4000, media_type="application/json")

    live, cfg = _served(app)
    try:
        with pytest.raises(ToolchainUnnamed) as unnamed:
            named_toolchain(frozenset(), cfg)
    finally:
        live.stop()

    said = str(unnamed.value).removeprefix("the worker did not name its toolchain: ")
    assert said.startswith("UnicodeDecodeError")
    assert len(said) <= 200


def test_a_question_of_the_toolchain_past_its_cap_is_refused_unread():
    with TestClient(service.app) as client:
        reply = client.post(
            "/toolchain",
            content=b'{"helpers": ["' + b"x" * 100_000 + b'"]}',
            headers={"Content-Type": "application/json"},
        )

    assert reply.status_code == 413


def test_a_worker_that_cannot_be_reached_names_no_toolchain():
    with pytest.raises(ToolchainUnnamed):
        named_toolchain(frozenset(), Settings(worker_url="http://127.0.0.1:9"))


@pytest.mark.parametrize(
    ("named", "read"),
    [(_ELSEWHERE, _ELSEWHERE), ("not one", None), (None, None)],
)
def test_a_closure_s_leaf_is_read_with_the_toolchain_it_names_where_it_names_one(named, read):
    entry = {"key": _KEY, "hit": False, "error": None}
    if named is not None:
        entry["toolchain"] = named

    (reported,) = worker._leaves_reported([entry], worker.engine_release())

    assert reported["toolchain"] == read


def test_no_closure_leaf_s_toolchain_is_read_beside_another_engine_release():
    entry = {"key": _KEY, "hit": False, "error": None, "toolchain": toolchain_identity()}

    (reported,) = worker._leaves_reported([entry], "0.0.0+another")

    assert reported["toolchain"] is None


def _with(**parts):
    """This process's toolchain with ``parts`` set to other values."""
    own = (part.partition("=")[::2] for part in toolchain_identity().split(";"))
    return ";".join(f"{name}={parts.get(name, value)}" for name, value in own)


@pytest.mark.parametrize(
    ("named", "told"),
    [
        (_with(build123d="build123d==0.0.1", runtime="1" * 64), "build123d, runtime differ"),
        (toolchain_identity() + ";extra=1", "its form differs"),
    ],
    ids=["two parts", "an extra part"],
)
def test_a_toolchain_other_than_this_api_s_is_refused_naming_only_its_own_parts(named, told):
    # Only this process's part names are told, so nothing the worker chose is repeated.
    with pytest.raises(ToolchainUnnamed, match=f"this API's: {told}$"):
        accepted_toolchain(named, frozenset())


@pytest.mark.parametrize(
    ("said", "read"),
    [("memory", "memory"), ("later", "later"), ("because", None), (7, None), (None, None)],
)
def test_why_a_leaf_built_beside_others_is_worth_sending_again_is_read_only_where_it_is_one(
    said, read
):
    entry = {"key": _KEY, "hit": False, "error": "no", "again": said, "peak": 4096}

    (reported,) = worker._leaves_reported([entry], worker.engine_release(), again=True)
    (plain,) = worker._leaves_reported([entry], worker.engine_release())

    assert (reported["again"], reported["peak"]) == (read, 4096)
    assert "again" not in plain
