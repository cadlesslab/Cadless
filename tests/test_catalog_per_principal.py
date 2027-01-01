"""Each principal's own received catalogue, on a build that hosts several people.

The marketplace is the one shared place; what a principal receives from it is
theirs, as a local install's catalogue is its user's. These go through the API
with a resolver registered the way an add-on registers one.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from cadless.config import settings
from cadless.identity import Principal, register_principal_resolver
from cadless.identity import unregister_principal_resolver as _unregister
from cadless.store import Store

HEADER = "X-Test-Principal"


def _by_header(request):
    return Principal(request.headers.get(HEADER, "anonymous"))


def as_(who: str) -> dict[str, str]:
    return {HEADER: who}


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    """A build hosting several people, with nothing bundled."""
    monkeypatch.setattr(settings, "catalog_root", tmp_path / "catalog")
    store = Store(db_path=tmp_path / "db.sqlite", artifacts_dir=tmp_path / "artifacts")
    asyncio.run(store.init())
    register_principal_resolver(_by_header)
    app = create_app(store=store)
    try:
        with TestClient(app) as client:
            yield client, store
    finally:
        _unregister()


def _own_catalogue_item(store: Store, owner: str) -> tuple[int, int]:
    """A catalogue project filed under ``owner``, as their received item loads."""

    async def make():
        project = await store.create_project("Alice's kit", catalog_item_id="kit", owner=owner)
        version = await store.add_version(project.id, "make it", "result = 1\n", True, owner=owner)
        return project.id, version.id

    return asyncio.run(make())


# Every route that changes a project, as its owner would call it.
WRITES = [
    ("patch", "/projects/{pid}", {"name": "mine now"}),
    ("delete", "/projects/{pid}", None),
    ("post", "/projects/{pid}/revert", {}),
    ("post", "/projects/{pid}/current", {"version_id": "{vid}"}),
    ("post", "/versions/{vid}/rerun", None),
    ("post", "/versions/{vid}/reparametrize", {"params": {}}),
    ("post", "/projects/{pid}/generate", {"prompt": "taller"}),
    ("post", "/projects/{pid}/chat", {"message": "taller"}),
]


@pytest.mark.parametrize(("method", "path", "body"), WRITES, ids=[f"{m} {p}" for m, p, _ in WRITES])
def test_a_principal_s_own_catalogue_item_is_read_only_to_them(hosted, method, path, body):
    client, store = hosted
    pid, vid = _own_catalogue_item(store, "alice")
    url = path.format(pid=pid, vid=vid)
    if body is not None:
        body = {k: (vid if v == "{vid}" else v) for k, v in body.items()}
        answer = client.request(method.upper(), url, json=body, headers=as_("alice"))
    else:
        answer = client.request(method.upper(), url, headers=as_("alice"))
    assert answer.status_code == 403, answer.text
    assert "read-only" in answer.json()["detail"]
