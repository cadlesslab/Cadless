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
import json
import urllib.request
from pathlib import Path
from typing import Any

import cadless
from cadless import item_key

#: The most bytes read of a release's report: a real one is a few hundred.
MOST_REPORT_BYTES = 64 * 1024

#: How long, in seconds, a release's report is waited for where it is fetched.
FETCH_WAIT_SECS = 30.0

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
    """``found`` where it is a report. Raises :class:`ReportUnreadable` where it is not."""
    digests = found.get("digests") if isinstance(found, dict) else None
    if (
        not isinstance(found, dict)
        or not isinstance(found.get("engine"), str)
        or not item_key.is_toolchain(found.get("toolchain"))
        or not isinstance(digests, dict)
        or any(not _is_digest(digests.get(name)) for name in _DIGESTS)
        or not isinstance(found.get("run_and_bake_files", {}), dict)
    ):
        raise ReportUnreadable("it is not a toolchain report of a release")
    return found


def _is_digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def expected(source: str) -> dict[str, Any]:
    """The report a release published, read from the file or the ``https`` address ``source``.

    Raises :class:`ReportUnreadable` where it cannot be read, is past
    :data:`MOST_REPORT_BYTES`, or is not a report.
    """
    try:
        if source.startswith("https://"):
            with urllib.request.urlopen(source, timeout=FETCH_WAIT_SECS) as answer:  # noqa: S310
                data = answer.read(MOST_REPORT_BYTES + 1)
        elif "://" in source:
            raise ReportUnreadable("only a file or an https address is read")
        else:
            with open(source, "rb") as handle:
                data = handle.read(MOST_REPORT_BYTES + 1)
    except OSError as failed:
        raise ReportUnreadable(f"it could not be read: {failed}") from failed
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
            said += f" (the files that differ: {', '.join(changed)})" if changed else ""
        found.append(said)
    mine, theirs = _parts(here["toolchain"]), _parts(release["toolchain"])
    for name in ("build123d", "ocp", "python", "platform"):
        if mine[name] != theirs[name]:
            found.append(_said(name, mine[name], theirs[name]))
    if not found and here["toolchain"] != release["toolchain"]:
        found.append(
            f"toolchain: this installation's is {here['toolchain']}, the release's is "
            f"{release['toolchain']}"
        )
    return found


def _said(name: str, mine: str, theirs: str) -> str:
    return f"{name}: this installation's is {mine}, the release's is {theirs}: {_USUAL_CAUSE[name]}"


def _parts(toolchain: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in toolchain.split(";"))
