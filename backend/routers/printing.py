"""Printing a version on a 3D printer, or preparing one to be carried there.

Slicing and sending are separate calls on purpose. Slicing is the step that can
say how long the print will take and how much filament it will eat, and those
are the numbers someone wants before committing a couple of hours of machine
time. So ``/slice`` answers with them and puts nothing on the wire, and the
second step is deliberate.

There are two second steps, because there are two kinds of deployment. One that
shares a network with the printer sends the job. One that does not -- anything
in a datacentre, where the device is on the *user's* network -- hands the job
back as a file. Which is on offer is `cadless.printing.actions`, and every route
below that could act on it is gated by the same rule rather than by the UI
having drawn the right button.

The sliced file is written beside the meshes it came from, in the version's own
artifact directory, and is not registered as an artifact: it is an intermediate
for one device, not a format the project exports. Ownership still holds, because
the directory is reached through the meshes' rows on the scoped view -- a
version that is not the caller's never yields a path here.

Both the slicer and the socket are blocking, so each runs off the event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import logging
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from backend.catalog_state import is_catalog_project, preview_refusal
from backend.deps import get_store
from cadless import (
    exporters,
    mesh_files,
    print_fit,
    print_plate,
    printer_profile,
    printing,
    slicing,
    user_settings,
)
from cadless.artifact_kinds import parts_held, placements
from cadless.assembly_check import part_labels
from cadless.config import settings
from cadless.scoped_store import ScopedStore
from cadless.store import ScriptVersion

#: The header a caller must send to reach anything here.
#:
#: Not a secret and not authentication -- its whole job is to stop a request
#: being a CORS "simple request". The rest of this API is reached with a JSON
#: body, which forces a ``Content-Type`` the browser will not send cross-site
#: without asking first, so the origin allow-list is consulted and a foreign
#: page is turned away. The routes below take no body, and a body-less POST is
#: simple: no preflight, no allow-list, no refusal. Without this, any page the
#: operator happened to visit could ``fetch(..., {mode: "no-cors"})`` this port
#: and start a print on their machine -- blind, but the filament is real.
#:
#: A browser cannot attach a custom header cross-site without a preflight, and
#: ``<img>`` and form posts cannot attach one at all, so requiring it puts these
#: routes back behind the allow-list that already guards the rest.
ACTION_HEADER = "x-cadless-action"


async def require_action_header(x_cadless_action: str | None = Header(default=None)) -> None:
    """Refuse a request that did not have to ask the browser's permission first."""
    if not x_cadless_action:
        raise HTTPException(
            status_code=403,
            detail=f"This endpoint requires the {ACTION_HEADER} header.",
        )


#: Why a mode turned a request away, in the words the reader needs.
_REFUSALS = {
    printing.MODE_OFF: "Printing is switched off on this deployment.",
    printing.MODE_DOWNLOAD: (
        "This deployment prepares files to download and does not send to a printer."
    ),
    printing.MODE_AUTO: "This deployment does not allow that.",
}


def require_mode(*allowed: str) -> Callable[[], Coroutine[Any, Any, None]]:
    """Refuse a request the deployment's printing mode does not permit.

    A dependency rather than a line inside each handler, so which routes are
    gated is readable from the decorators and adding one forces the decision.
    That is not hypothetical tidiness: the connection test was written without a
    gate precisely because nothing said the set existed, and it is the route
    that dials the most freely.
    """

    async def check() -> None:
        current = printing.mode()
        if current not in allowed:
            raise HTTPException(status_code=409, detail=_REFUSALS[current])

    return check


router = APIRouter(
    prefix="/printing",
    tags=["printing"],
    dependencies=[Depends(require_action_header)],
)

#: The sliced file's name inside the version's artifact directory.
GCODE_NAME = "print.gcode"


#: How long a slice waits for the slice gate, while a print of several plates
#: holds it, before it is told to come back. Such a print holds the gate for
#: each of its runs, and a request left waiting behind all of them is worse
#: than a sentence saying so. Behind any other slice a request queues without a
#: limit, as it always did: that wait is one slicer run at most.
GATE_WAIT_SECS = 30.0

#: How often a slice waiting for the gate looks again at what holds it.
_GATE_LOOK_SECS = 1.0

#: What the plates' G-code passing the shared cap is said as.
_PAST_THE_CAP = (
    "the plates' G-code together passed the {cap}-byte cap this deployment holds one "
    "print to (CADLESS_SLICER_MAX_BYTES)."
)

#: The longest a print of several plates may take, all its slicer runs
#: together; each run gets the slicer's own timeout or what is left of this,
#: whichever is less. Its G-code is held, all plates together, to the one cap
#: a single job is held to (``CADLESS_SLICER_MAX_BYTES``).
PLATES_DEADLINE_SECS = 2 * slicing.DEFAULT_TIMEOUT

#: Where a slice of plates keeps its 3MF files and the jobs not yet in place: a
#: directory inside the version's own, so the jobs reach their names with a
#: rename on one filesystem rather than a copy a stop could cut short.
PLATE_SCRATCH_PREFIX = ".cadless-plate-"

_PLATE_JOB = re.compile(r"print-plate-([1-9][0-9]*)-of-([1-9][0-9]*)\.gcode")


def plate_job_name(plate: int, plates: int) -> str:
    """The name of plate ``plate``'s job in a print of ``plates`` plates.

    The count is in every name, so a set short of a plate -- a process stopped
    while moving them into place -- is seen to be short rather than read as a
    print of fewer plates.
    """
    return f"print-plate-{plate}-of-{plates}.gcode"


def job_names() -> tuple[str, ...]:
    """Every name a sliced job may take in a version's directory: the one job of a
    print on one plate, then each plate's of a print on several."""
    return (
        GCODE_NAME,
        *(
            plate_job_name(plate, plates)
            for plates in range(2, print_plate.MOST_PLATES + 1)
            for plate in range(1, plates + 1)
        ),
    )


#: The way forward for a model in parts whose files cannot be printed: building
#: it writes a file for every part, where re-running one in parts is refused.
BUILD_AGAIN = "Building it again makes a version with an STL file for every part."


class AddressBody(BaseModel):
    """An address to test. Optional: omitted means the saved one."""

    model_config = ConfigDict(extra="forbid")

    address: str | None = None


def _saved_address() -> str:
    """The configured printer address, or ``""``."""
    return str(user_settings.load().get("printer_address") or "")


logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class _Pieces:
    """What a version is printed from: the files it keeps, and the parts placing them.

    ``files`` are what the job is dated against and filed beside. A version
    built before solids were kept is printed from its STL files, one per part
    in part order, and ``parts`` is ``None``. One kept in solids keeps a GLB of
    each distinct solid, ``files`` in the solids' order, and ``parts`` places
    them: each part's STL is derived from them for the slicer, and kept for
    that call alone. ``world`` is its STL files, one per part in part order,
    where it still keeps every one: what it is printed from where its solids
    cannot be derived.
    """

    files: list[str]
    parts: list[dict] | None = None
    world: list[str] | None = None

    @property
    def count(self) -> int:
        """How many parts are printed."""
        return len(self.files) if self.parts is None else len(self.parts)


class _MeshesUnread(Exception):
    """The parts' meshes could not be derived from the solids the version keeps,
    said as the sentence the person slicing reads."""


def _on_meshes[T](pieces: _Pieces, slice_them: Callable[[list[str]], T]) -> T:
    """``slice_them`` handed an STL per part, in part order: the version's own, or ones
    derived from its solids into a directory that lives for this call alone.

    A version kept in solids is printed from the meshes it keeps, each part
    where the build placed it, so a plate of them is laid out from what the
    part files would have held. Past the most triangles one plate takes, or
    three times as many points, counted from the files before any mesh is
    decoded, nothing is derived, held to that bound in one piece as in several:
    a stored file's claims are a stranger's. Where they cannot be derived, the
    version is printed from its STL files while it keeps every one, as it was
    before solids were kept; otherwise :class:`_MeshesUnread` says why.
    """
    if pieces.parts is None:
        return slice_them(pieces.files)
    most = print_plate.MOST_TRIANGLES
    with tempfile.TemporaryDirectory(prefix="cadless-derived-") as scratch:
        try:
            meshes = exporters.derive_each(
                "stl", pieces.files, pieces.parts, scratch, most_triangles=most
            )
        except (OSError, ValueError) as refused:
            why = _underived(refused, pieces.count, most)
        else:
            return slice_them(meshes)
    logger.warning("a print could not derive its parts' meshes from its solids: %s", why)
    if pieces.world is not None:
        return slice_them(pieces.world)
    raise _MeshesUnread(why)


def _underived(refused: Exception, count: int, most: int) -> str:
    """Why a version's meshes were not derived from its solids, as the person slicing reads it."""
    if isinstance(refused, mesh_files.MeshTooLarge) and refused.what == "triangles":
        held = "The parts' meshes hold" if count > 1 else "The model's mesh holds"
        total = f"more than {most:,}" if refused.at_least else f"{refused.held:,}"
        return f"{held} {total} triangles together; one plate takes at most {most:,}."
    if isinstance(refused, mesh_files.MeshTooLarge):
        return (
            f"The parts' meshes would be built of {refused.held:,} points, past the "
            f"{refused.most:,} a plate of {most:,} triangles takes, so nothing was sliced."
        )
    return (
        "A part's mesh could not be derived from the solids this version keeps, "
        "so nothing was sliced."
    )


def _kept_in_solids(version: ScriptVersion | None, artifacts: list) -> _Pieces | None:
    """The version as its kept solids print it, or ``None`` where it is not kept in
    solids or a solid a part places has no mesh on disk: it is then printed from
    its part files, as a version built before solids were kept is."""
    placed = placements(version.parts if version is not None else None)
    if placed is None:
        return None
    meshes = {a.part: a.path for a in artifacts if a.kind == "solid_glb"}
    wanted = sorted({solid for solid, _ in placed})
    if wanted != list(range(len(wanted))) or any(
        solid not in meshes or not os.path.exists(meshes[solid]) for solid in wanted
    ):
        return None
    world = sorted((a for a in artifacts if a.kind == "stl"), key=lambda a: a.part)
    kept_whole = len(world) == len(version.parts) and all(os.path.exists(a.path) for a in world)
    return _Pieces(
        [meshes[solid] for solid in wanted],
        list(version.parts),
        [a.path for a in world] if kept_whole else None,
    )


async def _print_pieces(store: ScopedStore, version_id: int) -> _Pieces:
    """What the version is printed from, or a 404, or a 409 when its STL files are
    not one per part. Also the ownership gate.

    Every part or none. A model held in several parts prints as plates of
    them, and a print missing one would be a fragment of something somebody
    asked to be printed whole -- reported as a successful job while hours of
    filament went into the wrong set of shapes. Declining is what makes that a
    sentence somebody reads instead.

    A preview's files are the package's own, which a slicer is never handed.
    """
    refused = await preview_refusal(store, version_id, "printed")
    if refused is not None:
        raise HTTPException(status_code=409, detail=refused)
    artifacts = await store.list_artifacts(version_id)
    version = await store.get_version(version_id)
    kept = _kept_in_solids(version, artifacts)
    if kept is not None:
        return kept
    names = version.parts if version is not None else None
    in_parts = parts_held(names, [a.kind for a in artifacts]) > 1
    pieces = sorted((a for a in artifacts if a.kind == "stl"), key=lambda a: a.part)
    # Before the files on disk, so a part is never named by its place among files
    # that are not one per part.
    why = _not_one_file_per_part(version, artifacts, len(pieces)) if pieces else None
    if why is not None:
        raise HTTPException(
            status_code=409, detail=f"{why} {await _way_forward(store, version, in_parts)}"
        )
    gone = [i for i, a in enumerate(pieces) if not os.path.exists(a.path)]
    if gone or not pieces:
        if in_parts:
            labels = _part_names(version, len(pieces))
            lacks = (
                f"is missing the STL file of {_listed([labels[i] for i in gone])}"
                if gone
                else "has no STL files"
            )
            detail = f"This model {lacks}, so it is not printed."
        else:
            detail = "This version has no STL to print."
        raise HTTPException(
            status_code=404, detail=f"{detail} {await _way_forward(store, version, in_parts)}"
        )
    return _Pieces([a.path for a in pieces])


async def _way_forward(store: ScopedStore, version: ScriptVersion | None, in_parts: bool) -> str:
    """What makes a version with an STL file for every part, said to the person refused.

    Re-running is refused for a model in parts, and building anything is refused
    for a catalog item, which is read-only, so each is pointed at what it can do.
    """
    catalog = version is not None and await is_catalog_project(store, version.project_id)
    if catalog:
        again = "built again" if in_parts else "re-run"
        return f"Catalog items are read-only, so it can only be {again} from a clone of it."
    return BUILD_AGAIN if in_parts else "Re-run it to export one."


def _not_one_file_per_part(
    version: ScriptVersion | None, artifacts: list, files: int
) -> str | None:
    """Why the version's ``files`` STL files are not one per part, or ``None``.

    Checking that each listed file exists cannot see a part that has no file
    listed at all, so the parts are counted from everything that records them.
    The record and the files can disagree -- a clone that lost an STL file kept
    every part's name, and a package can carry fewer STL files than its other
    files hold parts -- and either way, what the files would print is not the
    model.
    """
    names = version.parts if version is not None else None
    named = len(names) if names else None
    held = parts_held(names, [a.kind for a in artifacts])
    if files < held:
        return (
            f"This model is in {held} parts, but only {files} of them "
            f"{'has' if files == 1 else 'have'} an STL file, "
            "so none of it is printed: a plate without the others would print an "
            "incomplete set."
        )
    if named is not None and named < files:
        # Fewer names than files: which files are the parts cannot be told. More
        # names than files is the case above, since the names count towards held.
        return (
            f"This model's record names {named} parts, but it has {files} STL files, "
            "so which of them are its parts cannot be told and none is printed."
        )
    return None


def _jobs(directory: str) -> list[str]:
    """The paths of the job a version's directory holds, one per plate, or a 409.

    One job, or one complete set of plate jobs, and nothing else: a set short of
    a plate, or a job of each kind, is not one print, and handing over any of it
    could print part of a kit as though it were the kit. Only plain files count,
    never a link, and the directory is read once.
    """
    one = False
    plates: dict[int, set[int]] = {}
    with os.scandir(directory) as entries:
        for entry in entries:
            named = _PLATE_JOB.fullmatch(entry.name)
            if entry.name != GCODE_NAME and named is None:
                continue
            if not stat.S_ISREG(entry.stat(follow_symlinks=False).st_mode):
                continue
            if named is None:
                one = True
                continue
            plate, count = int(named.group(1)), int(named.group(2))
            if 2 <= count <= print_plate.MOST_PLATES and plate <= count:
                plates.setdefault(count, set()).add(plate)
    if not one and not plates:
        raise HTTPException(status_code=409, detail="This version has not been sliced yet.")
    if one and not plates:
        return [os.path.join(directory, GCODE_NAME)]
    if not one and len(plates) == 1:
        [(count, found)] = plates.items()
        if found == set(range(1, count + 1)):
            return [os.path.join(directory, plate_job_name(k, count)) for k in range(1, count + 1)]
    raise HTTPException(
        status_code=409,
        detail="This version's sliced plates are not one complete print. Slice it again.",
    )


def _gcode_for(
    pieces: list[str], saved: dict | None = None, plate: int | None = None
) -> tuple[str, str]:
    """The sliced job for these parts, and what names its plate, or a 409 saying
    what is wrong with it.

    A print on one plate is its one job, asked for with no plate or plate 1,
    and named by nothing. A print on several is asked for a plate at a time, and
    each plate's job is named "plate k of n"; asking for none is a 409 saying
    how many there are, and asking past them a 404. A job removed while it is
    looked at -- a slice of the version putting a new one in place -- is a 409
    to slice it again. Blocking, so the routes run it off the event loop.

    Newer than every part, not merely present. A failed re-slice discards its
    part-file and leaves the last good job under this name, and a rerun rewrites
    the mesh in place without touching it -- so "a file is there" is not "a file
    for the shape that is there now", and the gap between them is a print of the
    wrong object.

    **And sliced for the printer that is configured now.** The mesh's own
    timestamp used to answer both questions, because the slicing profile was a
    constant. It is the user's since the build volume became configurable, and
    the refusal this router produces for an oversized model ends with "set your
    printer's real size in Settings" -- so correcting the bed and then sending is
    a sequence the product actively invites. Without this check that sends the
    job cut for the old bed, whose moves run off the new one.
    """
    try:
        jobs = _jobs(os.path.dirname(pieces[0]))
    except FileNotFoundError:
        raise HTTPException(
            status_code=409, detail="This job was replaced while it was read. Slice it again."
        ) from None
    plates = len(jobs)
    if plates > 1 and plate is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"This model prints as {plates} plates, each a job of its own: "
                f"ask for one with plate=1 to plate={plates}."
            ),
        )
    if plate is not None and plate > plates:
        has = "one plate" if plates == 1 else f"{plates} plates"
        raise HTTPException(
            status_code=404, detail=f"This job has {has}, so there is no plate {plate}."
        )
    path = jobs[(plate or 1) - 1]
    named = f"plate {plate} of {plates}" if plates > 1 else ""
    was = slicing.sliced_under(path)
    # An empty fingerprint is a job from a build that did not write one. Refusing
    # those would make an upgrade re-slice everything for a mismatch there is no
    # evidence of; a recorded one that disagrees is evidence.
    if was and was != slicing.profile_fingerprint(printer_profile.profile_from_settings(saved)):
        raise HTTPException(
            status_code=409,
            detail="This job was sliced for a different printer. Slice it again.",
        )
    try:
        sliced_at = os.path.getmtime(path)
    except FileNotFoundError:
        raise HTTPException(
            status_code=409, detail="This job was replaced while it was read. Slice it again."
        ) from None
    if sliced_at < max(os.path.getmtime(piece) for piece in pieces):
        raise HTTPException(
            status_code=409,
            detail="This model has changed since it was sliced. Slice it again.",
        )
    return path, named


@router.get("/filament", dependencies=[Depends(require_mode(printing.MODE_AUTO))])
async def filament() -> dict:
    """How much filament the machine says it has left.

    Its own figure rather than a count kept here. A tally of what this tool has
    printed would drift the moment somebody printed from the panel or changed the
    cartridge, and the printer already knows.

    **Never an error.** This is one extra fact on the way into a confirmation
    dialog, and a printer that is off, unreachable or has no cartridge must not
    be able to stop a print being offered — every one of those answers `ok:
    false` with a reason and nothing else changes.

    Gated on `auto` because it dials the printer: a download-only deployment has
    no address to ask and nothing to ask it about.
    """
    address = await asyncio.to_thread(_saved_address)
    if not address:
        return {"ok": False, "detail": "No printer address is configured.", "percent": None}

    outcome = await asyncio.to_thread(printing.fetch_status, address)
    if not outcome.ok:
        return {"ok": False, "detail": outcome.detail, "percent": None}

    fields = outcome.fields
    saved = await asyncio.to_thread(user_settings.load)
    capacity = printer_profile.cartridge_grams(saved)
    percent = fields.get("filament_percent")
    return {
        "ok": True,
        "detail": "",
        # None when the machine reports no cartridge: the figure it keeps
        # showing there is the last one, and stale.
        "percent": percent,
        "loaded": fields.get("filament_loaded", False),
        "colour": fields.get("filament_colour"),
        # Only when somebody has said how much a full one holds. Without that,
        # a percentage is all there honestly is.
        "grams_left": None if percent is None or capacity is None else capacity * percent / 100,
        "cartridge_grams": capacity,
    }


@router.get("/capability")
async def capability() -> dict:
    """What this installation can currently do, so the UI can say so up front.

    Answered before anything is attempted: a Print button that explains what is
    missing beats one that fails after slicing for two minutes. Not gated by the
    mode -- reporting that printing is off is the one thing an off deployment
    still has to be able to say.
    """
    binary = await asyncio.to_thread(slicing.find_slicer)
    address = await asyncio.to_thread(_saved_address)
    allowed = printing.actions(
        slicer_available=binary is not None, address_configured=bool(address)
    )
    return {
        "slicer_available": binary is not None,
        "slicer_path": binary or "",
        "slicer_hint": "" if binary else slicing.INSTALL_HINT,
        "printer_configured": bool(address),
        # Whether a printer address can be recorded here at all. Without it,
        # "no address yet" on somebody's laptop and "no address is possible"
        # on a hosted build are the same two booleans on the wire, and the UI
        # has to tell one reader to go and fix something and the other that
        # there is nothing to fix.
        "can_configure": not settings.require_identity,
        "mode": printing.mode(),
        # What the UI should offer. Two booleans rather than one mode string,
        # because the caller's question is "which buttons" and answering it here
        # keeps the rule in one place instead of restating it in TypeScript.
        "can_send": allowed.send,
        "can_download": allowed.download,
        # The switches the chat's Forge and Assembly options depend on, which
        # the server honours only while each is on. Reported here because this
        # route answers on every build, while a hosted one's front door may
        # refuse its settings routes outright — and a chat that could only read
        # them there would never offer an option the server would honour.
        "forge_enabled": bool(settings.forge_enabled),
        "assembly_enabled": bool(settings.assembly_enabled),
    }


@router.post("/test", dependencies=[Depends(require_mode(printing.MODE_AUTO))])
async def test_connection(body: AddressBody | None = None) -> dict:
    """Open and close the printer's job port, then ask what it is doing.

    Takes an address so the Settings panel can check a value before saving it;
    falls back to the saved one so the same route serves a plain "is it there?".

    The status read is what makes the answer worth having: a port that accepts a
    connection says the path is open, and the device naming its own state says
    the thing at the other end is the printer.

    The most tightly gated route here, because it is the only one that dials an
    address the *caller* supplies rather than one an operator saved.
    """
    # A build that refuses settings writes can never save what is being tested,
    # so testing leads nowhere and only offers the dialling. Testing before
    # saving is this route's whole purpose; where saving is impossible the
    # purpose is gone and the capability should be too.
    if settings.require_identity:
        raise HTTPException(
            status_code=409,
            detail="This build does not store a printer address, so there is nothing to test.",
        )

    address = (body.address if body else None) or _saved_address()
    if not address:
        raise HTTPException(status_code=400, detail="No printer address is configured.")
    outcome = await asyncio.to_thread(printing.probe, address)
    status = (
        await asyncio.to_thread(printing.fetch_status, address)
        if outcome.ok
        else printing.StatusOutcome(False, "not asked: the job port did not answer")
    )
    return {
        "ok": outcome.ok,
        "detail": outcome.detail,
        "reason": outcome.reason,
        "status": status.fields if status.ok else {},
        "status_detail": status.detail,
    }


@router.post(
    "/versions/{version_id}/slice",
    dependencies=[Depends(require_mode(printing.MODE_AUTO, printing.MODE_DOWNLOAD))],
)
async def slice_version(
    version_id: int,
    request: Request,
    scale_to_fit: bool = False,
    plates: bool = False,
    store: ScopedStore = Depends(get_store),
) -> dict:
    """Slice the version's mesh, or plates of its parts, and say what it costs.

    ``plates`` is the caller saying it can offer a print of several plates, a
    plate at a time. Without it a kit that overflows one plate is refused as it
    always was, so a caller that knows of one job only is never handed several.

    A missing slicer is reported as its own outcome rather than an error status:
    the UI turns it into installation guidance, and a 500 would read as a bug in
    the tool instead of something the reader can fix.

    Serialised on the app's slice gate -- the slicer is a heavy parser reading
    untrusted geometry inside this container, so one at a time.
    """
    pieces = await _print_pieces(store, version_id)
    saved = await asyncio.to_thread(user_settings.load)

    volume = printer_profile.build_volume(saved)
    version = await store.get_version(version_id)
    out_path = os.path.join(os.path.dirname(pieces.files[0]), GCODE_NAME)
    profile = printer_profile.profile_from_settings(saved)
    if pieces.count > 1:
        return await _slice_plate(request, pieces, version, volume, profile, scale_to_fit, plates)

    fit_to = None
    rotate = 0.0

    # Answered before the slicer runs, because the answer is already known. The
    # version carries its bounding box, and a model that fits in no orientation
    # costs a slicer run to be told "All objects are outside of the print
    # volume" -- which names neither the model's size nor the printer's.
    if version is not None:
        why = print_fit.too_big_for(version.bbox, volume)
        if why:
            offer = print_fit.scale_offer(version.bbox, volume)
            # Asked to scale with nothing to scale to -- a bed the skirt leaves no
            # room on, or a model so far over that its offer comes to nothing --
            # the refusal stands, rather than the slicer being handed a target
            # with a side of nothing or asked for a print nobody was offered.
            if not scale_to_fit or offer is None:
                # Not a dead end any more: most of the catalogue is furniture at
                # real scale, so for that half the plain refusal was always the
                # last word. The offer is returned beside the refusal and nothing
                # is sliced until it comes back accepted.
                #
                # Beside it, how far past the bed this is, counted in parts. That
                # is still two ways out and a measurement, not three ways out:
                # this version is one piece, and building it again in parts is
                # no promise that one of each part would share a plate, so it is
                # not offered as a remedy. It goes in `detail` because that is
                # the part of this reply a panel is certain to show, and this
                # reply has a reader outside this tree. Scaling and turning keep
                # their own shapes.
                split = print_fit.split_offer(version.bbox, volume)
                return {
                    "ok": False,
                    "detail": (
                        why if split is None else f"{why} {print_fit.split_sentence(split)}"
                    ),
                    "slicer_missing": False,
                    "stats": {},
                    "scale_offer": (
                        None
                        if offer is None
                        else {"percent": offer.percent, "size": list(offer.size)}
                    ),
                }
            # The box the offer was worked out against: the room, or the model's
            # own box at the offer's scale where the slicer's reach is what binds.
            fit_to = offer.fit_to
            # The turn those numbers assume, actually taken. The slicer fits each
            # axis against the matching one, so laying the model the other way
            # round than the offer assumed prints a different size than the one
            # somebody agreed to.
            if offer is not None and offer.turned:
                rotate = print_fit.QUARTER_TURN
        # The quarter turn `too_big_for` allows, actually taken. Without it that
        # allowance was a claim about a capability nothing in the tool had. Only
        # reachable when the model fits, since a model that fits turned is not
        # one `too_big_for` refuses.
        elif print_fit.needs_quarter_turn(version.bbox, volume):
            rotate = print_fit.QUARTER_TURN

    def slice_one(meshes: list[str]) -> slicing.SliceOutcome:
        return slicing.slice_mesh(
            meshes[0],
            out_path,
            profile=profile,
            fit_to=fit_to,
            rotate_degrees=rotate,
            center=(volume.width / 2, volume.depth / 2),
        )

    try:
        async with _slice_gate(request):
            outcome = await asyncio.to_thread(_on_meshes, pieces, slice_one)
    except _MeshesUnread as unread:
        return {"ok": False, "detail": str(unread), "slicer_missing": False, "stats": {}}
    return {
        "ok": outcome.ok,
        "detail": outcome.detail,
        "slicer_missing": outcome.missing,
        "stats": outcome.stats,
        # What the slicer said about a print it nonetheless made. It matters most
        # here, where the tool is the one that proposed the scale.
        "warning": outcome.warning,
        # Only of a job that exists. A failed slice produced nothing, scaled or
        # otherwise, and saying it was scaled describes a print that is not there.
        "scaled": outcome.ok and fit_to is not None,
    }


def _listed(names: list[str]) -> str:
    """``names`` as a sentence lists them: "a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _part_names(version: ScriptVersion | None, count: int) -> list[str]:
    """What each part is called in a refusal and in the slicer's object list.

    Read through ``part_labels`` rather than taken from the record as it
    stands, which numbers a part its build did not label from zero.
    """
    parts = version.parts if version is not None else None
    names = [part["name"] for part in parts] if parts and len(parts) == count else None
    return part_labels(count, names)


def _plates_hold_the_gate(app: Any) -> bool:
    return bool(getattr(app.state, "slicing_plates", False))


@contextlib.asynccontextmanager
async def _slice_gate(request: Request) -> AsyncIterator[None]:
    """Hold the app's slice gate, queueing behind whatever holds it.

    Behind a print of several plates -- marked on the app while one runs, see
    :func:`_slice_plate` -- the wait is held to :data:`GATE_WAIT_SECS`, counted
    while one holds the gate and afresh once it has let go, and past it the
    answer is a 503. Behind anything else the wait has no limit, as before
    plates existed. The holder is looked at again every
    :data:`_GATE_LOOK_SECS`, since a print of plates can take the gate after
    this request began to wait; the one request for the gate stands while it is
    looked at, so waiters are served in the order they came, as before.
    """
    app = request.app
    gate: asyncio.Lock = app.state.slice_gate
    acquiring = asyncio.ensure_future(gate.acquire())
    behind_plates_since: float | None = None
    try:
        while True:
            if not _plates_hold_the_gate(app):
                behind_plates_since = None
            elif behind_plates_since is None:
                behind_plates_since = time.monotonic()
            look = _GATE_LOOK_SECS
            if behind_plates_since is not None:
                left = behind_plates_since + GATE_WAIT_SECS - time.monotonic()
                if left <= 0:
                    raise HTTPException(
                        status_code=503,
                        detail="The slicer is busy with a print of several plates. "
                        "Try again in a few minutes.",
                    )
                look = min(look, left)
            done, _ = await asyncio.wait({acquiring}, timeout=look)
            if done:
                acquiring.result()
                break
    except BaseException:
        # Given up, or cancelled: the gate is let go if it was had in that race.
        if acquiring.done() and not acquiring.cancelled() and acquiring.exception() is None:
            gate.release()
        else:
            acquiring.cancel()
        raise
    try:
        yield
    finally:
        app.state.slicing_plates = False
        gate.release()


def _clear_jobs(directory: str, keep: str) -> None:
    """Remove every job in ``directory`` but ``keep``, each with its fingerprint.

    What cannot be removed is left: :func:`_jobs` refuses a directory holding
    more than one print, so a job left behind is never handed over as another's.
    """
    for name in job_names():
        if name == keep:
            continue
        for path in (name, name + slicing.PROFILE_SUFFIX):
            with contextlib.suppress(OSError):
                os.remove(os.path.join(directory, path))


def remove_plate_leftovers(artifacts_dir: str, older_than: float) -> list[str]:
    """Remove the scratch directories slices of plates left in version
    directories, last changed more than ``older_than`` seconds ago.

    A slice removes its own when it ends; one is left only by a process that
    stopped mid-slice. A directory older than a slice can take belongs to no
    slice still running. Only a real directory is removed, never a link.
    """
    removed: list[str] = []
    cutoff = time.time() - older_than
    if not os.path.isdir(artifacts_dir):
        return removed
    with os.scandir(artifacts_dir) as versions:
        for version in versions:
            if not version.is_dir(follow_symlinks=False):
                continue
            # A version removed meanwhile has nothing left to sweep.
            with contextlib.suppress(FileNotFoundError), os.scandir(version.path) as entries:
                for entry in entries:
                    if not entry.name.startswith(PLATE_SCRATCH_PREFIX):
                        continue
                    found = entry.stat(follow_symlinks=False)
                    if stat.S_ISDIR(found.st_mode) and found.st_mtime < cutoff:
                        shutil.rmtree(entry.path, ignore_errors=True)
                        removed.append(entry.path)
    return removed


Sliced = tuple[int, list[tuple[list[int], slicing.SliceOutcome]]]


def _plate_then_slice(
    pieces: list[str],
    directory: str,
    names: list[str],
    volume: printer_profile.BuildVolume,
    profile: dict[str, str],
    most: int,
    on_plates: Callable[[], None] = lambda: None,
) -> str | Sliced:
    """Lay the parts out, slice each plate, and put the jobs in place; or return
    why the parts cannot be printed.

    ``pieces`` are the parts' meshes, wherever they are, and ``directory`` is
    the version's, where the jobs go. Returns how many plates the parts take
    and, for each plate sliced, its
    parts and what the slicer made of it. Slicing stops at the first plate the
    slicer refuses. ``most`` is the most plates the caller can take, and
    ``on_plates`` is called once the parts are known to take several.

    The plates are only the slicer's input, so they live for this call alone,
    in a scratch directory inside the version's (:data:`PLATE_SCRATCH_PREFIX`).
    On one plate the job is written where it always was. On several, each plate
    is sliced into the scratch directory and the jobs are moved into place only
    once every plate has sliced, so a print is replaced whole or not at all: a
    refused plate, or a job that cannot be moved in, leaves the earlier print
    as it was. Once a print is in place,
    the job of the other kind goes, so the directory never holds two prints.

    The plates together are held to one deadline, :data:`PLATES_DEADLINE_SECS`,
    and to the one byte cap a single job has: each run is given what is left of
    both, so a kit of many plates costs no more time or disk than that.
    """
    with tempfile.TemporaryDirectory(prefix=PLATE_SCRATCH_PREFIX, dir=directory) as scratch:

        def plate_path(number: int) -> str:
            return os.path.join(scratch, f"plate-{number}.3mf")

        made = print_plate.make_plates(pieces, names, volume, plate_path, most)
        if isinstance(made, str):
            return made
        if len(made) == 1:
            outcome = slicing.slice_mesh(
                plate_path(1), os.path.join(directory, GCODE_NAME), profile=profile, arrange=False
            )
            if outcome.ok:
                _clear_jobs(directory, keep=GCODE_NAME)
            return 1, [(made[0], outcome)]
        on_plates()
        sliced: list[tuple[list[int], slicing.SliceOutcome]] = []
        deadline = time.monotonic() + PLATES_DEADLINE_SECS
        bytes_left = settings.slicer_max_bytes
        for number, parts in enumerate(made, start=1):
            time_left = deadline - time.monotonic()
            if time_left <= 0 or bytes_left <= 0:
                said = (
                    f"slicing stopped, having used up the {PLATES_DEADLINE_SECS:.0f}s a print "
                    "of plates is given."
                    if time_left <= 0
                    else _PAST_THE_CAP.format(cap=settings.slicer_max_bytes)
                )
                sliced.append((parts, slicing.SliceOutcome(False, said)))
                return len(made), sliced
            job = os.path.join(scratch, f"plate-{number}.gcode")
            outcome = slicing.slice_mesh(
                plate_path(number),
                job,
                profile=profile,
                arrange=False,
                timeout=min(slicing.DEFAULT_TIMEOUT, time_left),
                max_bytes=bytes_left,
            )
            if (
                not outcome.ok
                and bytes_left < settings.slicer_max_bytes
                and (f"{bytes_left}-byte cap" in outcome.detail)
            ):
                # Stopped at what the plates before it left of the cap: said as
                # the print's cap, which is the one the reader can look up.
                outcome = dataclasses.replace(
                    outcome, detail=_PAST_THE_CAP.format(cap=settings.slicer_max_bytes)
                )
            sliced.append((parts, outcome))
            if not outcome.ok:
                return len(made), sliced
            bytes_left -= os.path.getsize(job)
        # The earlier print is set aside in the scratch directory rather than
        # removed, and put back if the new one cannot be moved in whole.
        earlier = os.path.join(scratch, "earlier")
        os.mkdir(earlier)
        set_aside: list[str] = []
        placed: list[str] = []
        try:
            for name in job_names():
                for path in (name, name + slicing.PROFILE_SUFFIX):
                    if os.path.lexists(os.path.join(directory, path)):
                        os.replace(os.path.join(directory, path), os.path.join(earlier, path))
                        set_aside.append(path)
            for number in range(1, len(made) + 1):
                job = os.path.join(directory, plate_job_name(number, len(made)))
                done = os.path.join(scratch, f"plate-{number}.gcode")
                # The fingerprint first: a job without one is read as one an
                # older build left, and taken whatever printer it was cut for.
                if os.path.exists(done + slicing.PROFILE_SUFFIX):
                    os.replace(done + slicing.PROFILE_SUFFIX, job + slicing.PROFILE_SUFFIX)
                    placed.append(job + slicing.PROFILE_SUFFIX)
                os.replace(done, job)
                placed.append(job)
        except OSError:
            for path in placed:
                with contextlib.suppress(OSError):
                    os.remove(path)
            for path in set_aside:
                with contextlib.suppress(OSError):
                    os.replace(os.path.join(earlier, path), os.path.join(directory, path))
            failed = slicing.SliceOutcome(
                False, "The sliced plates could not be put in place. Slice it again."
            )
            return len(made), [(parts, failed) for parts in made]
        return len(made), sliced


async def _slice_plate(
    request: Request,
    pieces: _Pieces,
    version: ScriptVersion | None,
    volume: printer_profile.BuildVolume,
    profile: dict[str, str],
    scale_to_fit: bool,
    plates: bool,
) -> dict:
    """Slice a version built in parts as plates holding one of each part between them.

    The fit is asked of each part against the bed rather than of the assembled
    box, which a model built in parts can overrun. Nothing is scaled or
    turned as a whole: parts are made to fit each other, so shrinking a plate
    of them would print a set that no longer goes together, and no scale is ever
    offered for one.

    Parts that share one plate answer exactly as a one-piece model does. Parts
    that take several -- only for a caller that asked with ``plates`` --
    answer with the same fields and ``plates`` beside them: each plate's
    number, the names of its parts, and what slicing it said. The top-level
    ``stats`` stay empty then, since no one job's figures are the print's.
    """
    if scale_to_fit:
        raise HTTPException(
            status_code=409,
            detail="A model in parts prints at its real size, so it is never scaled to fit.",
        )
    names = _part_names(version, pieces.count)
    most = print_plate.MOST_PLATES if plates else 1
    directory = os.path.dirname(pieces.files[0])

    def mark() -> None:
        # Read by the requests waiting for the gate, which bound their wait
        # behind a print of plates; cleared when the gate is let go.
        request.app.state.slicing_plates = True

    def plate_then_slice() -> str | Sliced:
        try:
            return _on_meshes(
                pieces,
                lambda meshes: _plate_then_slice(
                    meshes, directory, names, volume, profile, most, mark
                ),
            )
        except _MeshesUnread as unread:
            return str(unread)

    async with _slice_gate(request):
        result = await asyncio.to_thread(plate_then_slice)
    if isinstance(result, str):
        return {
            "ok": False,
            "detail": result,
            "slicer_missing": False,
            "stats": {},
            "scale_offer": None,
        }
    count, sliced = result
    if count == 1:
        [(_, outcome)] = sliced
        return {
            "ok": outcome.ok,
            "detail": outcome.detail,
            "slicer_missing": outcome.missing,
            "stats": outcome.stats,
            "warning": outcome.warning,
            "scaled": False,
        }
    failed = next(((number, o) for number, (_, o) in enumerate(sliced, start=1) if not o.ok), None)
    if failed is None:
        detail = f"The parts are laid out on {count} plates, each a print of its own."
    else:
        number, outcome = failed
        detail = f"Plate {number} of {count} was not sliced, so no plate was kept: {outcome.detail}"
    warnings = [
        f"Plate {number}: {o.warning}" for number, (_, o) in enumerate(sliced, start=1) if o.warning
    ]
    return {
        "ok": failed is None,
        "detail": detail,
        "slicer_missing": failed is not None and failed[1].missing,
        "stats": {},
        "warning": " ".join(warnings),
        "scaled": False,
        "plates": [
            {
                "plate": number,
                "parts": [names[i] for i in parts],
                "ok": o.ok,
                "detail": o.detail,
                "stats": o.stats,
                "warning": o.warning,
            }
            for number, (parts, o) in enumerate(sliced, start=1)
        ],
    }


@router.post(
    "/versions/{version_id}/send",
    dependencies=[Depends(require_mode(printing.MODE_AUTO))],
)
async def send_version(
    version_id: int,
    plate: int | None = Query(default=None, ge=1),
    store: ScopedStore = Depends(get_store),
) -> dict:
    """Put the already-sliced job on the printer: of a print on several plates,
    the plate asked for.

    Refuses to slice implicitly. Reaching here without a sliced file means the
    confirmation step was skipped, and quietly slicing would send a print nobody
    had seen the numbers for.
    """
    # The same rule the capability answer is built from, asked again here. A
    # saved address does not by itself mean this host can reach a printer: a
    # build that refuses settings writes can still be holding one an earlier,
    # local launch of the same data directory saved, and that device is on
    # somebody else's network.
    address = _saved_address()
    if not address:
        raise HTTPException(status_code=400, detail="No printer address is configured.")
    if not printing.actions(slicer_available=True, address_configured=True).send:
        raise HTTPException(
            status_code=409,
            detail="This build does not send to printers. Download the job instead.",
        )

    pieces = await _print_pieces(store, version_id)
    saved = await asyncio.to_thread(user_settings.load)
    gcode_path, named = await asyncio.to_thread(_gcode_for, pieces.files, saved, plate)

    name = f"cadless-{version_id}" + (f"-plate-{plate}" if named else "")
    outcome = await asyncio.to_thread(printing.send_gcode, address, gcode_path, name=name)
    return {
        "ok": outcome.ok,
        "detail": outcome.detail,
        "reason": outcome.reason,
        "bytes_sent": outcome.bytes_sent,
    }


@router.get(
    "/versions/{version_id}/gcode",
    dependencies=[Depends(require_mode(printing.MODE_AUTO, printing.MODE_DOWNLOAD))],
)
async def download_gcode(
    version_id: int,
    plate: int | None = Query(default=None, ge=1),
    store: ScopedStore = Depends(get_store),
) -> FileResponse:
    """Hand back the sliced job as a file: of a print on several plates, the
    plate asked for.

    The half of printing that works from anywhere. A deployment in a datacentre
    has no route to a printer on somebody's own network and no honest way to get
    one, but it can still do the part the user cannot: turn the model into a job
    their machine will accept, so what they carry over is ready to print rather
    than a mesh they have to slice themselves.

    Served rather than regenerated: this is the same file `/slice` produced and
    `/send` would have sent.
    """
    pieces = await _print_pieces(store, version_id)
    saved = await asyncio.to_thread(user_settings.load)
    path, named = await asyncio.to_thread(_gcode_for, pieces.files, saved, plate)
    which = f"_{named.replace(' ', '_')}" if named else ""
    return FileResponse(
        path, media_type="text/x.gcode", filename=f"model_{version_id}{which}.gcode"
    )


@router.delete("/profile", dependencies=[Depends(require_mode(*printing.MODES))])
async def forget_profile() -> dict:
    """Forget every saved printer measurement, returning to the defaults.

    The same gap `forget_address` exists for, one field over: `save()` only ever
    sets, so a blank box means "leave this alone" -- right for a value somebody
    did not retype, and no way back for one they got wrong. Without this the only
    route to the defaults is editing `settings.json` by hand.

    All seven together rather than one at a time: a printer profile describes one
    machine, and half of one is not a smaller description of it. `user_settings.clear`
    accepts these because they are saved state rather than configuration.
    """
    await asyncio.to_thread(user_settings.clear, *printer_profile.PRINTER_PROFILE_LIMITS)
    return {"ok": True}


@router.delete("/address", dependencies=[Depends(require_mode(*printing.MODES))])
async def forget_address() -> dict:
    """Forget the saved printer address.

    Its own route because the settings endpoint only ever sets: a blank field
    there means "leave this alone", which is right for a key someone did not
    retype but leaves a mistyped address unfixable short of editing the file by
    hand.

    Reachable in every mode on purpose, which is why the gate names them all
    rather than being absent. Removing an address is the recovery from having
    the wrong one, and a deployment that has switched printing off is exactly
    where somebody wants the stale one gone.
    """
    try:
        user_settings.clear("printer_address")
    except ValueError as exc:
        # A build that refuses settings writes refuses this too. It answers the
        # way the settings endpoint does rather than as an unhandled error --
        # which is what it was, on the one build where a stale address is worth
        # removing most.
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True}
