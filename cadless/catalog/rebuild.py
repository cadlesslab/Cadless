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

import hashlib
import logging
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from cadless import exporters
from cadless.artifact_kinds import ASSEMBLY_FILES, PART_KINDS, SOLID_KINDS, parts_held, placements
from cadless.assembly_motion import MOTION_FILE, MOTION_KIND
from cadless.assembly_tree import MAX_PARTS
from cadless.catalog.pack import MAX_ENTRIES, MAX_UNCOMPRESSED_BYTES
from cadless.config import Settings
from cadless.item_key import ItemKeyError, helpers_called, leaf_key, read_recipe
from cadless.param_types import literal_types
from cadless.params import extract_params
from cadless.worker import ToolchainUnnamed, accepted_toolchain

logger = logging.getLogger(__name__)

#: The most steps one import rebuilds, chosen with room for a kit larger than any
#: the product shipped when it was set. Checked before the first build, so a
#: package past it costs no build to refuse.
MOST_STEPS = 32

#: The most bytes of code one step, or one item's recipe, may hold, far past any
#: a person writes. A step's code is held in this process while the step builds
#: and is parsed to key it, and a parse holds far more than the code weighs, so
#: this is what bounds what one sender's file of code costs to hold and parse,
#: and the longest stretch of a flatten that nothing interrupts: one recipe's gate.
MOST_CODE_BYTES = 512 * 1024

#: The most bytes one kit's script may hold: the script a closure's root is opened
#: as, every distinct recipe of the kit in it once. A ceiling of its own, since a
#: kit of hundreds of small recipes holds more than any one of them may. No
#: higher, since the script is parsed whole wherever it is gated, and a parse
#: holds far more than the text weighs. Only the engine writes a step this
#: large, as the one step of the package it opens a closure with; a step a
#: package brings is held to :data:`MOST_CODE_BYTES`.
MOST_SCRIPT_BYTES = 1280 * 1024

#: The most bytes of code a package's steps, or the recipes of a closure's
#: items, may hold together, a step's counted again for every step that names
#: it, since each step reads and builds its own. The cap above bounds what one
#: file of code costs; this bounds how many times an import pays it, which a
#: package could otherwise make the cap above times its steps.
MOST_PACKAGE_CODE_BYTES = 2 * 1024 * 1024

#: The most parts one step's rebuild may build where it keeps a file of every
#: part kind for each part: there the number of parts is what lets a few lines
#: of code leave thousands of files.
MOST_PARTS = 64

#: The most parts one step's rebuild may build where it keeps them in solids: a
#: file of each solid kind for each distinct solid, and a placement for each
#: part. Its files grow with the distinct solids, which the kept-file and
#: kept-byte caps below bound, so the parts are held to what a manifest reads a
#: step kept in solids under, which is also what a schema-2 tree may place:
#: a nested kit opens as one step whose parts are its tree's placements.
#:
#: Rejected: raising :data:`MOST_PARTS` for every step. A step kept in part
#: files would then be bounded by the kept-file cap alone, a change to what a
#: format-1 package of many parts may leave.
MOST_PLACED_PARTS = MAX_PARTS

#: The most bytes, and the most files, an import keeps of what its rebuilds wrote,
#: counted after each step. They are the ceilings a package is read under, so an
#: import keeps no more of what its rebuilds wrote than a package of this format
#: could have brought.
MOST_KEPT_BYTES = MAX_UNCOMPRESSED_BYTES
MOST_KEPT_FILES = MAX_ENTRIES

#: The most bytes an import keeps of the one step the engine wrote to open a
#: closure: a kit's solids, each as a mesh and as a STEP, and its whole. A
#: ceiling of its own, as the kit's script has (:data:`MOST_SCRIPT_BYTES`): a
#: kit of hundreds of solids keeps more than any package of files may bring,
#: and nothing of it was brought, every byte being what the engine built. No
#: higher, since it is what one sender's import may leave on the data volume.
MOST_KIT_KEPT_BYTES = 8 * MAX_UNCOMPRESSED_BYTES

#: Seconds of rebuilding after which an import starts no further step; each
#: step's clock is also cut to what is left of them. Each step otherwise has the
#: bake clock, the one items are authored under, so a kit that took minutes to
#: author is not refused for taking them again; this bounds how long one import
#: can hold the worker however many steps it brings. It is checked between
#: steps, and a step's clock bounds the step's run rather than all the time the
#: step takes, so an import can end past this by about one step's clock.
IMPORT_BUDGET_SECS = 900.0


class RebuildRefused(Exception):
    """A step did not rebuild as one to keep, or the package is past a cap: it is not imported.

    ``too_large`` is set where the package asked for more than an import is
    given, as opposed to code that no longer builds or builds what could not be
    measured again.
    """

    def __init__(self, reason: str, *, too_large: bool = False) -> None:
        super().__init__(reason)
        self.too_large = too_large


class RebuildUnavailable(Exception):
    """Nothing could rebuild the package now: no worker, or none that could take the build.

    Not the package's fault, so it is reported as unavailable, never as a
    package that does not build. ``transient`` is set where the worker was busy
    with other builds for all the step could wait: asking again later can work,
    where with no worker, or one whose answer was final, it cannot.
    """

    def __init__(self, reason: str, *, transient: bool = False) -> None:
        super().__init__(reason)
        self.transient = transient


@dataclass(frozen=True)
class RebuiltStep:
    """What one step's rebuild left: its files, its measurements and its key.

    ``files`` maps each artifact key a manifest uses (``stl``, ``stl:1``,
    ``assembly``, ``assembly_glb``, ``solid_glb:1``) to the file the rebuild
    wrote. ``volume`` and ``bbox`` are in the units the step is authored in, as
    a manifest records them. ``placements`` says, for a step kept in solids,
    which solid each part places and where, as a manifest records it, and is
    ``None`` for any other. ``key`` is the step's leaf key, or ``None`` with
    ``unkeyed`` saying why.
    """

    index: int
    files: dict[str, Path]
    volume: float | None
    bbox: tuple[float, float, float] | None
    parts: list[str] | None
    key: str | None
    unkeyed: str | None
    placements: list[dict] | None = None


Rebuilder = Callable[..., object]


def refuse_past_step_cap(steps: int) -> None:
    """Raise :class:`RebuildRefused`, as too large, for more steps than :data:`MOST_STEPS`."""
    if steps > MOST_STEPS:
        raise RebuildRefused(
            f"this package has {steps} steps, and an import rebuilds at most {MOST_STEPS}",
            too_large=True,
        )


def refuse_past_code_cap(index: int, size: int, most: int | None = None) -> None:
    """Raise :class:`RebuildRefused`, as too large, for step ``index``'s code of
    ``size`` bytes past ``most``: :data:`MOST_CODE_BYTES` unless given, and
    :data:`MOST_SCRIPT_BYTES` for the one step the engine wrote to open a closure."""
    most = MOST_CODE_BYTES if most is None else most
    if size > most:
        raise RebuildRefused(
            f"step {index}'s code is {size} bytes, and an import rebuilds at most "
            f"{most} bytes of code a step",
            too_large=True,
        )


def refuse_past_package_code_cap(size: int) -> None:
    """Raise :class:`RebuildRefused`, as too large, for steps whose code comes to
    ``size`` bytes together, past :data:`MOST_PACKAGE_CODE_BYTES`."""
    if size > MOST_PACKAGE_CODE_BYTES:
        raise RebuildRefused(
            f"this package's steps hold {size} bytes of code together, and an import "
            f"rebuilds at most {MOST_PACKAGE_CODE_BYTES} bytes of code together",
            too_large=True,
        )


def require_builder(settings: Settings) -> None:
    """Refuse, with :class:`RebuildUnavailable`, an import this engine has no
    build worker to rebuild.

    Decided by how this engine is configured alone, so a caller can make this
    refusal before it has anything to rebuild, rather than at the end of a wait.
    """
    if not settings.worker_url:
        raise RebuildUnavailable(
            "importing a package rebuilds its steps on the build worker, and this engine "
            "has none configured"
        )


def rebuild_steps(
    codes: Sequence[str],
    out_dir: Path,
    *,
    scale: float,
    settings: Settings,
    rebuild: Rebuilder | None = None,
    clock: Callable[[], float] = time.monotonic,
    most_code: int | None = None,
    most_kept: int | None = None,
) -> list[RebuiltStep]:
    """Rebuild each step's code in order into ``out_dir``, or refuse the package.

    ``codes`` are the steps' code in step order, ``scale`` the millimetres in one
    authoring unit. Each step's code is taken from ``codes`` when its turn comes
    and not kept past it, so a sequence that reads it then holds one step's code
    at a time. Each step is built into ``out_dir / "step-<n>"`` on the bake
    clock, or on what is left of the import's budget where that is less, one at
    a time, so an import holds one build slot at once.

    ``rebuild`` is :func:`cadless.pipeline.rebuild` unless given. Unless given,
    the build must go to the worker: a package's code is somebody else's, and
    run beside the API it would hold none of the worker's confinement. A caller
    that passes its own answers for where it runs.

    ``most_code`` is the most bytes a step's code may hold: a step's cap unless
    given, and the script's for the step the engine wrote to open a closure.
    ``most_kept`` is the most bytes the steps' rebuilds may leave together:
    :data:`MOST_KEPT_BYTES` unless given.

    Raises :class:`RebuildRefused` past :data:`MOST_STEPS`, for a step's code
    past ``most_code`` before it is built, when a step's code does not
    build or runs past its clock, when the worker reports that a step built a
    solid that would not be read back to be measured again, for a step of more
    than :data:`MOST_PARTS` parts kept in part files or :data:`MOST_PLACED_PARTS`
    kept in solids, when what the steps rebuilt so far comes to more than
    ``most_kept`` bytes or :data:`MOST_KEPT_FILES`, and when the budget runs
    out; and :class:`RebuildUnavailable` when nothing could run it.
    """
    refuse_past_step_cap(len(codes))
    if rebuild is None:
        require_builder(settings)
        from cadless.pipeline import rebuild  # noqa: PLC0415 - the pipeline imports the catalog

    started = clock()
    rebuilt: list[RebuiltStep] = []
    # By a digest of the code rather than the code, which would keep every
    # step's code held to the end.
    keys: dict[tuple[str, str | None], tuple[str | None, str | None]] = {}
    kept_bytes = kept_files = 0
    most_kept = MOST_KEPT_BYTES if most_kept is None else most_kept
    for index, code in enumerate(codes, start=1):
        encoded = code.encode("utf-8")
        refuse_past_code_cap(index, len(encoded), most_code)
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
        )
        res = outcome.result
        if res.unavailable:
            # Why the worker gave nothing is how this machine runs its builds,
            # and the refusal goes to whoever sent the package: logged, not sent.
            logger.warning("step %d of an import could not be rebuilt: %s", index, res.error)
            raise RebuildUnavailable(
                f"step {index} could not be rebuilt now: the build worker was busy with other "
                "builds"
                if res.busy
                else f"step {index} could not be rebuilt: the build worker gave no result for it",
                transient=res.busy,
            )
        if not outcome.ok:
            if res.timed_out:
                # On a clock the budget cut short, running out of it is the
                # import being too large, not the step failing to build.
                raise RebuildRefused(
                    f"step {index} did not rebuild within {wall:g} s",
                    too_large=wall < settings.bake_exec_timeout_secs,
                )
            raise RebuildRefused(
                f"step {index} no longer builds: {outcome.error or 'the build failed'}"
            )
        if res.valid is False:
            # Kept, it would be refused the first time it is measured again.
            raise RebuildRefused(f"step {index} builds a solid that is not a valid closed solid")
        files = _written(step_dir)
        names = [part["name"] for part in res.parts] if res.parts else None
        placed = _placed(res.parts, files)
        kinds = [key.split(":", 1)[0] for key in files]
        parts = parts_held(names, kinds)
        in_part_files = placed is None or any(kind in PART_KINDS for kind in kinds)
        most = MOST_PARTS if in_part_files else MOST_PLACED_PARTS
        if parts > most:
            kept_as = "in part files" if in_part_files else "in solids"
            raise RebuildRefused(
                f"step {index} built {parts} parts, and an import keeps at most {most} a step "
                f"kept {kept_as}",
                too_large=True,
            )
        kept_files += len(files)
        kept_bytes += sum(path.stat().st_size for path in files.values())
        if kept_files > MOST_KEPT_FILES or kept_bytes > most_kept:
            raise RebuildRefused(
                f"by step {index} this package's rebuild came to {kept_files} files of "
                f"{kept_bytes} bytes, and an import keeps at most {MOST_KEPT_FILES} files of "
                f"{most_kept} bytes",
                too_large=True,
            )
        # Per toolchain as well: one script built on two toolchains is two leaves.
        held = (hashlib.sha256(encoded).hexdigest(), res.toolchain)
        if held not in keys:
            keys[held] = step_key(code, res.toolchain)
        key, unkeyed = keys[held]
        rebuilt.append(
            RebuiltStep(
                index=index,
                files=files,
                volume=res.volume,
                bbox=res.bbox,
                parts=names,
                key=key,
                unkeyed=unkeyed,
                placements=placed,
            )
        )
    return rebuilt


def _placed(parts: list | None, files: dict[str, Path]) -> list[dict] | None:
    """Which solid each part places and where, for a step whose rebuild kept its
    solids; ``None`` for one that kept none.

    A rebuild that wrote kept solids without saying where its parts place them
    is refused: its files could only be drawn at a guess, and a manifest
    refuses a step holding them so.
    """
    kept = any(key.split(":", 1)[0] in SOLID_KINDS for key in files)
    placed = placements(parts)
    if not kept:
        return None
    if placed is None:
        raise RebuildRefused("the rebuild kept solids and did not say where its parts place them")
    return [{"solid": solid, "location": location} for solid, location in placed]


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
    for kind in SOLID_KINDS:
        for solid, path in enumerate(exporters.solid_files(step_dir, kind)):
            files[kind if solid == 0 else f"{kind}:{solid}"] = path
    whole = {name: kind for kind, name in ASSEMBLY_FILES.items()}
    for path in step_dir.iterdir():
        # Only a plain file is one: a directory or a link under the name would
        # be kept as a file nothing could read, and served as one.
        if not path.is_file() or path.is_symlink():
            continue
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


def step_key(code: str, toolchain: str | None) -> tuple[str | None, str | None]:
    """The step's leaf key on ``toolchain``, or ``None`` and the reason it has none.

    A package of this format declares no param types, so each is typed as its
    literal is written. That is what the code runs with, since nothing here
    overrides a value, so the key names the solid that was rebuilt.

    ``toolchain`` is the one the worker says it built the step on, taken only
    where it is the one this process builds the step on: another, whether from a
    worker of another tree or one that lies, would let the worker choose the key.
    A worker that names none, or could not name one, or names another, leaves the
    step unkeyed rather than keyed on its word; so does one of another engine
    release, whose toolchain the reply is not read for.
    """
    if toolchain is None:
        return None, (
            "the build worker did not name, in the form the key library writes "
            "and beside this API's own engine release, the toolchain it built this step on"
        )
    try:
        params = extract_params(code)
        types = literal_types(params)
        # Read once for both: a kit's script is parsed whole each time, in a
        # stretch that holds the process doing it.
        recipe = read_recipe(code)
        accepted_toolchain(toolchain, helpers_called(recipe))
        return leaf_key(recipe, params, types, toolchain), None
    except (ItemKeyError, ToolchainUnnamed) as error:
        return None, str(error)
