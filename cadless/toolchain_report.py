"""What this installation keys a leaf by, printed, and compared with a release's.

A leaf's key covers the toolchain that builds it (:func:`cadless.item_key.toolchain_identity`):
the kernel, the engine's run-and-bake files, the versions of every package
build123d runs on, and the shipped fonts. Two installations of one engine
version that differ in any of them compute different keys for the same recipe,
and neither finds what the other built. The commonest way to differ is an
install that did not use the release's constraints file, which takes whatever
versions each range allows on the day.

Nothing said so until a build missed. This says it: the report is what an
installation computes, a release publishes the report its worker image computes,
and :func:`differences` names each part in which the two disagree.

Read-only: it reads package metadata and the files the key already reads, and
writes nothing.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import threading
import urllib.request
from pathlib import Path
from typing import Any

import cadless
from cadless import item_key

#: The most bytes read of a release's report: a real one is a few hundred.
MOST_REPORT_BYTES = 64 * 1024

#: How long, in seconds, a release's report is waited for where it is fetched:
#: the whole of the fetch, its redirects and its reading together.
FETCH_WAIT_SECS = 30.0

#: What a report's engine version and the names of its files are written in. A
#: report is read from wherever its reader was pointed, and what it says is
#: printed: neither is taken as text of any other shape.
_VERSION = re.compile(r"[0-9A-Za-z.+!_-]{1,64}")
_FILE_NAME = re.compile(r"[0-9A-Za-z._/-]{1,128}")

_DIGESTS = ("requirements", "files", "fonts")

#: What usually explains each part differing, as the remedy to try first.
_USUAL_CAUSE = {
    "engine": "this is another engine version than the release: install the release's own wheel",
    "requirements": (
        "the packages build123d runs on are not at the release's versions: the usual cause "
        "is an install without the release's constraints file. Install again with "
        "`pip install -c cadless-<version>-constraints.txt`"
    ),
    "files": (
        "the engine's own run-and-bake files are not the release's: the package was "
        "changed after it was installed, or is another build of this version"
    ),
    "fonts": "the fonts shipped with the engine are not the release's",
    "build123d": (
        "the geometry kernel is not at the release's version: the usual cause is an install "
        "without the release's constraints file"
    ),
    "ocp": (
        "the geometry kernel is not at the release's version: the usual cause is an install "
        "without the release's constraints file"
    ),
    "python": "this is another Python than the release's images run",
    "platform": (
        "this is another platform than the release's images are built for, which keys "
        "leaves apart from theirs by design"
    ),
}


class ReportUnreadable(ValueError):
    """A release's report could not be read, or is not one."""


def report() -> dict[str, Any]:
    """What this installation keys a leaf by.

    ``engine`` is the engine's version; ``toolchain`` the text a leaf key
    covers for a recipe that calls no helper; ``digests`` the three parts of it
    that an installation can get wrong without changing its version:
    ``requirements`` (:func:`cadless.item_key.requirements_digest`), ``files``
    (the digest of ``run_and_bake_files``, each of the engine's run-and-bake
    files by the sha256 of its bytes) and ``fonts``
    (:func:`cadless.item_key.fonts_digest`).

    Raises :class:`cadless.item_key.ItemKeyError` as the toolchain's reading does.
    """
    package = Path(item_key.__file__).absolute().parent
    files = {
        name: hashlib.sha256((package / name).read_bytes()).hexdigest()
        for name in item_key.RUN_AND_BAKE_FILES
    }
    return {
        "engine": cadless.__version__,
        "toolchain": item_key.toolchain_identity(),
        "digests": {
            "requirements": item_key.requirements_digest(),
            "files": item_key.runtime_digest(files),
            "fonts": item_key.fonts_digest(),
        },
        "run_and_bake_files": files,
    }


def written(found: dict[str, Any]) -> str:
    """``found`` as the text a release carries: the same bytes for the same report."""
    return json.dumps(found, indent=2, sort_keys=True) + "\n"


def checked(found: object) -> dict[str, Any]:
    """``found`` where it is a report. Raises :class:`ReportUnreadable` where it is not.

    A report names its engine as a version, its toolchain in the form
    :func:`cadless.item_key.toolchain_identity` writes, each digest as a
    sha256, and each run-and-bake file by a plain name and the sha256 of its
    bytes: nothing in one that passes is other text than those.
    """
    digests = found.get("digests") if isinstance(found, dict) else None
    files = found.get("run_and_bake_files", {}) if isinstance(found, dict) else None
    if (
        not isinstance(found, dict)
        or not _is(_VERSION, found.get("engine"))
        or not item_key.is_toolchain(found.get("toolchain"))
        or not isinstance(digests, dict)
        or any(not _is_digest(digests.get(name)) for name in _DIGESTS)
        or not isinstance(files, dict)
        or any(not _is(_FILE_NAME, name) or not _is_digest(files[name]) for name in files)
    ):
        raise ReportUnreadable("it is not a toolchain report of a release")
    return found


def _is(shape: re.Pattern[str], value: object) -> bool:
    return isinstance(value, str) and shape.fullmatch(value) is not None


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def shown(text: object) -> str:
    """``text`` as it is safe to print: every character a terminal would act on
    rather than show -- an escape, a control, a change of direction -- written
    as its escape instead."""
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in str(text))


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Follow a redirect to an ``https`` address and to no other."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith("https://"):
            raise ReportUnreadable("it redirects to an address that is not https")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetched(source: str) -> bytes:
    """The first :data:`MOST_REPORT_BYTES` and one more of what ``source`` serves,
    within :data:`FETCH_WAIT_SECS` in all.

    Read in a thread that is given up on at the deadline: a socket's own
    timeout is for each wait, and a server that sends a byte now and then is
    never past it.
    """
    got: dict[str, Any] = {}

    def fetch() -> None:
        try:
            opener = urllib.request.build_opener(_HttpsOnly)
            with opener.open(source, timeout=FETCH_WAIT_SECS) as answer:
                got["data"] = answer.read(MOST_REPORT_BYTES + 1)
        except Exception as failed:  # handed to the caller, which says it
            got["failed"] = failed

    reading = threading.Thread(target=fetch, daemon=True)
    reading.start()
    reading.join(FETCH_WAIT_SECS)
    if "data" in got:
        return got["data"]
    if "failed" in got:
        raise got["failed"]
    raise ReportUnreadable(f"it did not arrive within {FETCH_WAIT_SECS:g} seconds")


def expected(source: str) -> dict[str, Any]:
    """The report a release published, read from the file or the ``https`` address ``source``.

    Raises :class:`ReportUnreadable` where it cannot be read, redirects to
    anything but ``https``, has not arrived within :data:`FETCH_WAIT_SECS`, is
    past :data:`MOST_REPORT_BYTES`, or is not a report.
    """
    try:
        if source.startswith("https://"):
            data = _fetched(source)
        elif "://" in source:
            raise ReportUnreadable("only a file or an https address is read")
        else:
            with open(source, "rb") as handle:
                data = handle.read(MOST_REPORT_BYTES + 1)
    except ReportUnreadable:
        raise
    except (OSError, http.client.HTTPException, ValueError) as failed:
        # What a server answers with is its own to choose, a status line that
        # is not one included: each is a report that could not be read, said in
        # text spelled out, and never an error of this command's.
        raise ReportUnreadable(f"it could not be read: {shown(failed)}") from failed
    if len(data) > MOST_REPORT_BYTES:
        raise ReportUnreadable(f"it is past {MOST_REPORT_BYTES} bytes")
    try:
        return checked(json.loads(data))
    except (ValueError, RecursionError) as failed:
        if isinstance(failed, ReportUnreadable):
            raise
        raise ReportUnreadable("it is not JSON") from failed


def differences(here: dict[str, Any], release: dict[str, Any]) -> list[str]:
    """Each part in which ``here`` is not what ``release`` published, as a sentence
    naming the part, both values and the usual cause; empty where they agree."""
    found = []
    if here["engine"] != release["engine"]:
        found.append(_said("engine", here["engine"], release["engine"]))
    for name in _DIGESTS:
        mine, theirs = here["digests"][name], release["digests"][name]
        if mine == theirs:
            continue
        said = _said(name, mine, theirs)
        if name == "files":
            ours, published = here["run_and_bake_files"], release.get("run_and_bake_files", {})
            changed = sorted(n for n in {*ours, *published} if ours.get(n) != published.get(n))
            said += f" (the files that differ: {shown(', '.join(changed))})" if changed else ""
        found.append(said)
    mine, theirs = _parts(here["toolchain"]), _parts(release["toolchain"])
    for name in ("build123d", "ocp", "python", "platform"):
        if mine[name] != theirs[name]:
            found.append(_said(name, mine[name], theirs[name]))
    if not found and here["toolchain"] != release["toolchain"]:
        found.append(
            f"toolchain: this installation's is {here['toolchain']}, the release's is "
            f"{shown(release['toolchain'])}"
        )
    return found


def _said(name: str, mine: str, theirs: str) -> str:
    return (
        f"{name}: this installation's is {mine}, the release's is {shown(theirs)}: "
        f"{_USUAL_CAUSE[name]}"
    )


def _parts(toolchain: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in toolchain.split(";"))
