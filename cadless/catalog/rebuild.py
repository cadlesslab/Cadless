"""Rebuilding a received package's steps, so what an import keeps is what the engine built.

A package carries each step's code and the files its author says that code
builds. Those files are the author's word: a different solid, a shape made to
look clear of its neighbour, or a file made to trip a viewer would read the same.
So an import runs every step's code again, on the build worker, and keeps only
what that run wrote and measured (ADR-0011 rule 2). The step's code is the recipe
the files are rebuilt from, and the engine computes its key.

Rejected: keeping the package's files beside the rebuild. Anything that later
reads a version's files -- the viewer, the slicer, a key -- would have two
answers, and the one from the package is the one this exists to keep out.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from cadless import exporters
from cadless.artifact_kinds import ASSEMBLY_FILES, PART_KINDS
from cadless.assembly_motion import MOTION_FILE, MOTION_KIND
from cadless.config import Settings
from cadless.item_key import ItemKeyError, helpers_called, leaf_key, toolchain_identity
from cadless.params import extract_params

logger = logging.getLogger(__name__)

#: The most steps one import rebuilds, chosen with room for a kit larger than any
#: the product shipped when it was set. Checked before the first build, so a
#: package past it costs no build to refuse.
MOST_STEPS = 32

#: Seconds of rebuilding after which an import starts no further step; each
#: step's clock is also cut to what is left of them. Each step otherwise has the
#: bake clock, the one items are authored under, so a kit that took minutes to
#: author is not refused for taking them again; this bounds how long one import
#: can hold the worker however many steps it brings.
IMPORT_BUDGET_SECS = 900.0
#: The most bytes of part meshes read to measure one step's motion: as many as a
#: binary STL of 200,000 triangles. The reading happens in this process, which
#: serves everyone, and the meshes are what a stranger's code built; past this
#: the step's motion is kept without its travel.
MOTION_MOST_BYTES = 84 + 50 * 200_000

#: The literal's Python types, as the key library names the types it keys.
_LITERAL_TYPES = {bool: "bool", int: "int", float: "float", str: "str"}


class RebuildRefused(Exception):
    """A step did not rebuild, or the package is past a cap: the package is not imported.

    ``too_large`` is set where the package asked for more than an import is
    given, as opposed to code that no longer builds.
    """

    def __init__(self, reason: str, *, too_large: bool = False) -> None:
        super().__init__(reason)
        self.too_large = too_large


class RebuildUnavailable(Exception):
    """Nothing could rebuild the package now: no worker, or none that could take the build.

    Not the package's fault, so it is reported as unavailable, never as a
    package that does not build.
    """


@dataclass(frozen=True)
class RebuiltStep:
    """What one step's rebuild left: its files, its measurements and its key.

    ``files`` maps each artifact key a manifest uses (``stl``, ``stl:1``,
    ``assembly``, ``assembly_glb``) to the file the rebuild wrote. ``volume`` and
    ``bbox`` are in the units the step is authored in, as a manifest records
    them. ``key`` is the step's leaf key, or ``None`` with ``unkeyed`` saying why.
    """

    index: int
    files: dict[str, Path]
    volume: float | None
    bbox: tuple[float, float, float] | None
    parts: list[str] | None
    key: str | None
    unkeyed: str | None


Rebuilder = Callable[..., object]


def rebuild_steps(
    codes: Sequence[str],
    out_dir: Path,
    *,
    scale: float,
    settings: Settings,
    rebuild: Rebuilder | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> list[RebuiltStep]:
    """Rebuild each step's code in order into ``out_dir``, or refuse the package.

    ``codes`` are the steps' code in step order, ``scale`` the millimetres in one
    authoring unit. Each step is built into ``out_dir / "step-<n>"`` on the bake
    clock, or on what is left of the import's budget where that is less, one at
    a time, so an import holds one build slot at once.

    ``rebuild`` is :func:`cadless.pipeline.rebuild` unless given. Unless given,
    the build must go to the worker: a package's code is somebody else's, and
    run beside the API it would hold none of the worker's confinement. A caller
    that passes its own answers for where it runs.

    Raises :class:`RebuildRefused` past :data:`MOST_STEPS`, when a step's code
    does not build or runs past its clock, and when the budget runs out; and
    :class:`RebuildUnavailable` when nothing could run it.
    """
    if len(codes) > MOST_STEPS:
        raise RebuildRefused(
            f"this package has {len(codes)} steps, and an import rebuilds at most {MOST_STEPS}",
            too_large=True,
        )
    if rebuild is None:
        if not settings.worker_url:
            raise RebuildUnavailable(
                "importing a package rebuilds its steps on the build worker, and this engine "
                "has none configured"
            )
        from cadless.pipeline import rebuild  # noqa: PLC0415 - the pipeline imports the catalog

    started = clock()
    rebuilt: list[RebuiltStep] = []
    for index, code in enumerate(codes, start=1):
        left = IMPORT_BUDGET_SECS - (clock() - started)
        if left <= 0:
            raise RebuildRefused(
                f"rebuilding this package took longer than the {IMPORT_BUDGET_SECS:g} s an "
                f"import is given, before step {index}",
                too_large=True,
            )
        step_dir = out_dir / f"step-{index}"
        step_dir.mkdir(parents=True)
        wall = min(settings.bake_exec_timeout_secs, left)
        config = settings.model_copy(update={"exec_timeout_secs": wall})
        outcome = rebuild(
            code,
            export_dir=str(step_dir),
            describe=False,
            config=config,
            export_scale=scale,
            motion_most_bytes=MOTION_MOST_BYTES,
        )
        res = outcome.result
        if res.unavailable:
            # The worker's reason can name where this machine keeps its files,
            # and the refusal goes to whoever sent the package: logged, not sent.
            logger.warning("step %d of an import could not be rebuilt: %s", index, res.error)
            raise RebuildUnavailable(
                f"step {index} could not be rebuilt now: the build worker could not take it"
            )
        if not outcome.ok:
            if res.timed_out:
                # On a clock the budget cut short, running out of it is the
                # import being too large, not the step failing to build.
                raise RebuildRefused(
                    f"step {index} did not rebuild within {wall:g} s",
                    too_large=wall < settings.bake_exec_timeout_secs,
                )
            raise RebuildRefused(f"step {index} no longer builds: {_told(outcome.error, settings)}")
        key, unkeyed = _key(code)
        rebuilt.append(
            RebuiltStep(
                index=index,
                files=_written(step_dir),
                volume=res.volume,
                bbox=res.bbox,
                parts=[part["name"] for part in res.parts] if res.parts else None,
                key=key,
                unkeyed=unkeyed,
            )
        )
    return rebuilt


def _written(step_dir: Path) -> dict[str, Path]:
    """The files a rebuild wrote, under the artifact keys a manifest gives them.

    Read off the names the build gives its files, so this agrees with whatever
    the build wrote rather than with what the build's reply says it wrote. A
    file under any other name -- a guide's drawing, a scratch file -- is not one
    the manifest records, and is removed so nothing else picks it up.
    """
    files: dict[str, Path] = {}
    for kind in PART_KINDS:
        for part, path in enumerate(exporters.exported_parts(step_dir, kind)):
            files[kind if part == 0 else f"{kind}:{part}"] = path
    whole = {name: kind for kind, name in ASSEMBLY_FILES.items()}
    for path in step_dir.iterdir():
        if path.name == MOTION_FILE:
            files[MOTION_KIND] = path
        elif path.name in whole:
            files[whole[path.name]] = path
    kept = set(files.values())
    for path in step_dir.iterdir():
        if path in kept:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    return files


def _told(error: str | None, settings: Settings) -> str:
    """A build's error as its sender may read it.

    The sender fixes their code by it, so it is passed on, but a build that
    failed writing its files names where they were going: under this machine's
    data and staging directories, which are nobody else's business.
    """
    text = error or "the build failed"
    # Every absolute spelling, since the run directory is named as resolved:
    # through any link, and from the working directory when configured relative.
    roots = {
        str(spelling)
        for root in (settings.worker_staging_root, settings.data_dir)
        for spelling in (Path(root).absolute(), Path(root).resolve())
    }
    # Longest first: a shorter root can appear inside a longer one, and replaced
    # first it would leave the rest of the longer one in the text.
    for root in sorted(roots, key=len, reverse=True):
        text = text.replace(root, "…")
    return text


def _key(code: str) -> tuple[str | None, str | None]:
    """The step's leaf key, or ``None`` and the reason the key library gives.

    A package of this format declares no param types, so each is typed as its
    literal is written. That is what the code runs with, since nothing here
    overrides a value, so the key names the solid that was rebuilt. A value of
    another type is left untyped and the library refuses the recipe for it.

    The toolchain named is this process's, where the key wants the one the leaf
    was built on, the worker's.
    """
    try:
        params = extract_params(code)
        types = {
            name: _LITERAL_TYPES[type(value)]
            for name, value in params.items()
            if type(value) in _LITERAL_TYPES
        }
        # TECH-DEBT: the key names this process's toolchain, not the worker's the
        # leaf was built on / key with the toolchain the worker reports with its build
        return leaf_key(code, params, types, toolchain_identity(helpers_called(code))), None
    except ItemKeyError as error:
        return None, str(error)
