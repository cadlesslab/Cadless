"""Reading an import through to the answer its job settles on.

`POST /packages/import` answers with a job, and what the import came to is read
from `GET /packages/import/{id}`. Most tests are about that outcome, not about
the job, so they read it as the response the route would have given had it run
in its request: a `done` job as a 200 carrying the item, a `refused` one as its
status, its sentence and, where it had one, its Retry-After.
"""

from __future__ import annotations

import time

import httpx
from fastapi.testclient import TestClient

# How long a test waits for a job to settle. Far past any import these tests
# run; reaching it is a job that never settles, which is a failure of its own.
SETTLE_WITHIN_SECS = 60.0


def send(
    client: TestClient,
    payload: bytes,
    *,
    content_type: str = "application/octet-stream",
    **params: str,
) -> httpx.Response:
    """Post ``payload`` as a package and return the answer its import settles on."""
    started = client.post(
        "/packages/import",
        content=payload,
        headers={"Content-Type": content_type},
        params=params,
    )
    return settled(client, started)


def settled(client: TestClient, started: httpx.Response) -> httpx.Response:
    """The answer an import settles on, given what its POST answered.

    A POST refused at once is that answer already.
    """
    if started.status_code != 202:
        return started
    job_id = started.json()["id"]
    give_up = time.monotonic() + SETTLE_WITHIN_SECS
    while True:
        read = client.get(f"/packages/import/{job_id}")
        assert read.status_code == 200, read.text
        job = read.json()
        if job["state"] == "done":
            return httpx.Response(200, json=job["result"])
        if job["state"] == "refused":
            headers = {"Retry-After": str(job["retry_after"])} if "retry_after" in job else {}
            return httpx.Response(job["status"], json={"detail": job["detail"]}, headers=headers)
        assert time.monotonic() < give_up, f"import job {job_id} never settled"
        time.sleep(0.01)


def settled_job(client: TestClient, started: httpx.Response) -> dict:
    """The job a POST answered with, read until it has settled, as the route gives it."""
    assert started.status_code == 202, started.text
    job_id = started.json()["id"]
    give_up = time.monotonic() + SETTLE_WITHIN_SECS
    while True:
        job = client.get(f"/packages/import/{job_id}").json()
        if job["state"] != "pending":
            return job
        assert time.monotonic() < give_up, f"import job {job_id} never settled"
        time.sleep(0.01)
