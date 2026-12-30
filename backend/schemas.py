"""Pydantic request/response models shared across routers."""

from __future__ import annotations

import json
from pathlib import PurePath

from pydantic import BaseModel, Field, model_serializer

from cadless.artifact_kinds import parts_held, placements
from cadless.assembly_tree import unnamed
from cadless.exporters import EXPORTERS
from cadless.llm.types import ContentBlock
from cadless.server_paths import told
from cadless.store import Artifact, ChatMessage, Project, ScriptVersion


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class ProjectRename(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class ProjectOut(BaseModel):
    # Every field is listed and mapped by hand in `of` below, which is what
    # keeps the project's owner off the wire: a client is only ever shown its
    # own projects, so the key they are filed under tells it nothing it did not
    # already assume and names other principals' key space if it ever differs.
    # Do not swap this for `from_attributes` — that would publish the column the
    # day it is added. `test_store_surface` holds this.
    id: int
    name: str
    created_at: str
    updated_at: str
    current_version_id: int | None = None
    branched_from_version_id: int | None = None
    # Catalog items are read-only: parameters can be viewed but not edited; the
    # user clones the item first to customize it.
    is_catalog: bool = False
    # Customize-from-catalog provenance (#22): a clone records the project it was
    # copied from; the resolved name + catalog id let the UI render a
    # "based on <name>" chip linking back to the catalog item. All None for
    # projects that are not clones (or whose source no longer resolves).
    derived_from_project_id: int | None = None
    derived_from_name: str | None = None
    derived_from_catalog_id: str | None = None

    @classmethod
    def of(
        cls,
        p: Project,
        *,
        is_catalog: bool = False,
        derived_from_name: str | None = None,
        derived_from_catalog_id: str | None = None,
    ) -> ProjectOut:
        return cls(
            id=p.id,
            name=p.name,
            created_at=p.created_at,
            updated_at=p.updated_at,
            current_version_id=p.current_version_id,
            branched_from_version_id=p.branched_from_version_id,
            is_catalog=is_catalog,
            derived_from_project_id=p.derived_from_project_id,
            derived_from_name=derived_from_name,
            derived_from_catalog_id=derived_from_catalog_id,
        )


class ArtifactOut(BaseModel):
    kind: str
    bytes: int
    # Which file of its kind this is. Without it a client can be handed three
    # files and have no way to ask for any particular one, because the kind is
    # all it could name them by. A model printed in one piece is always 0.
    part: int = 0

    @classmethod
    def of(cls, a: Artifact) -> ArtifactOut:
        return cls(kind=a.kind, bytes=a.bytes, part=a.part)


def served_error(error: str | None) -> str | None:
    """A stored error as it is served, with where the server keeps a file cut out.

    Cut when served, too: a row kept before errors were cut where they are made
    still names the server's directories.
    """
    return None if error is None else told(error)


class MessageOut(BaseModel):
    id: int
    seq: int
    role: str
    content: str | None
    status: str
    error: str | None
    version_id: int | None
    created_at: str
    blocks: list[ContentBlock] = []

    @classmethod
    def of(cls, m: ChatMessage) -> MessageOut:
        # Block-based transcript: the frontend renders from ``blocks`` only. A turn
        # persisted with plain ``content`` but no neutral blocks (e.g. a user message
        # from POST /chat) would otherwise render as nothing, so synthesize a single
        # text block from its content — matching the legacy version-derived path.
        blocks = list(m.blocks)
        if not blocks and m.content:
            blocks = [ContentBlock.of_text(m.content)]
        blocks = [_served_block(b) for b in blocks]
        return cls(
            id=m.id,
            seq=m.seq,
            role=m.role,
            content=m.content,
            status=m.status,
            error=served_error(m.error),
            version_id=m.version_id,
            created_at=m.created_at,
            blocks=blocks,
        )


def _servable(params: dict) -> dict:
    """``params`` as a reply can carry them.

    A version kept before a lone surrogate in its params was refused holds one,
    and a reply is UTF-8: served as kept, it failed the whole reply, every
    version listed beside it included. Each such character is served as ``?``,
    so two keys that differ only by one are served as one; what is kept is left
    as it is.
    """
    written = json.dumps(params, ensure_ascii=False)
    try:
        written.encode("utf-8")
    except UnicodeEncodeError:
        return json.loads(written.encode("utf-8", "replace"))
    return params


def _served_block(b: ContentBlock) -> ContentBlock:
    """``b`` as a transcript serves it.

    An attached image keeps its shape but sheds its payload: the transcript is
    re-fetched on every reload, and inlining the base64 would grow that response
    by every picture in the session. ``kind`` and ``media_type`` are all the UI
    needs to know it should ask for the bytes, which it does against the
    message's attachment endpoint.

    A failed tool's result holds a failure's words, cut as a stored error is.
    A failed build's is an object the transcript reads back, its code and
    findings beside its ``error``: only that is cut, and the rest is served as
    kept, since cutting the whole could leave it unreadable and a path in the
    code can be what was asked. A build's result stored before the model was
    told only the GLB's name says where the server kept it: that is served as
    the name. Any other block is a reply, code or a prompt.
    """
    if b.kind == "image" and b.data:
        return b.model_copy(update={"data": None})
    if b.kind == "tool_result" and b.is_error and isinstance(b.content, str):
        return b.model_copy(update={"content": _served_result(_served_failure(b.content))})
    if b.kind == "tool_result" and isinstance(b.content, str):
        return b.model_copy(update={"content": _served_result(b.content)})
    return b


def _served_result(content: str) -> str:
    """A tool's stored result, its build's model named by its file alone."""
    try:
        result = json.loads(content)
    except ValueError:
        return content
    if not isinstance(result, dict) or not isinstance(result.get("thumbnail"), str):
        return content
    return json.dumps({**result, "thumbnail": PurePath(result["thumbnail"]).name})


def _served_failure(content: str) -> str:
    """A failed tool's stored result, its failure's words cut."""
    try:
        result = json.loads(content)
    except ValueError:
        return told(content)
    if not isinstance(result, dict):
        return told(content)
    if not isinstance(result.get("error"), str):
        return content
    return json.dumps({**result, "error": told(result["error"])})


class PartOut(BaseModel):
    # The part number its files are served under, and the name its build gave it.
    index: int
    name: str
    path: list[str] = []
    color: list[float] | None = None
    # Of a build that kept its solids: the number of the solid's files the part
    # places, and where, as twelve numbers in millimetres in the build's frame.
    # Left out for a version built before solids were kept, whose parts are then
    # sent as they always were.
    solid: int | None = None
    location: list[float] | None = None

    @model_serializer(mode="wrap")
    def _placed_only_where_kept(self, handler):
        sent = handler(self)
        if self.solid is None or self.location is None:
            sent.pop("solid", None)
            sent.pop("location", None)
        return sent


def _parts_of(v: ScriptVersion, artifacts: list[Artifact]) -> list[PartOut]:
    """The parts the version holds files for, by the names its build gave them.

    The list describes the files, so every index in it is one a part route
    serves. A stored list that does not number exactly those parts -- none
    stored, an empty one, or one for a version with no files -- gives way to
    one unnamed part per part number, named as a build names a part it cannot
    label.
    """
    numbers = sorted({a.part for a in artifacts if a.kind in EXPORTERS})
    if v.parts is not None and [p["index"] for p in v.parts] == numbers:
        return [PartOut(**p) for p in v.parts]
    return [PartOut(index=i, name=unnamed(i)) for i in numbers]


#: How many of a version's kept parts one answer lists. A kit has hundreds of
#: parts, and a part's entry is a few hundred bytes, or a few thousand with
#: names as long and paths as deep as a part list keeps: an answer that listed
#: every part of the largest list a version keeps would be megabytes, made in
#: one piece. The rest are read from the version's ``kept-parts`` route, as
#: many again at a time.
MOST_KEPT_PARTS_LISTED = 256


def _kept_parts_of(
    v: ScriptVersion, artifacts: list[Artifact], listed: list[PartOut], start: int = 0
) -> tuple[list[PartOut], int] | None:
    """The parts of a version kept in solids from the ``start``-th on, at most
    :data:`MOST_KEPT_PARTS_LISTED` of them, and how many it has in all; where
    ``listed`` is not them already.

    A version kept in solids keeps a file of each distinct solid and none of any
    part, so the list of its part files is empty, or short. Its parts are then
    sent here, each with the solid it places and where: ``None`` for a version
    that is not kept in solids, for one a solid of whose is not served, and for
    one whose part files number its parts, which ``listed`` then names.
    """
    placed = placements(v.parts)
    if placed is None or [p.index for p in listed] == [p["index"] for p in v.parts or ()]:
        return None
    served = {a.part for a in artifacts if a.kind == "solid_glb"}
    if any(solid not in served for solid, _ in placed):
        return None
    kept = v.parts or []
    return [PartOut(**p) for p in kept[start : start + MOST_KEPT_PARTS_LISTED]], len(kept)


class KeptPartsOut(BaseModel):
    """Some of the parts of a version kept in solids: those from ``start`` on, and
    how many the version has in all. Empty, of none, for a version that lists no
    kept parts."""

    total: int
    start: int
    parts: list[PartOut]

    @classmethod
    def of(
        cls, v: ScriptVersion, artifacts: list[Artifact], *, unverified: bool, start: int
    ) -> KeptPartsOut:
        found = None if unverified else _kept_parts_of(v, artifacts, _parts_of(v, artifacts), start)
        parts, total = found or ([], 0)
        return cls(total=total, start=start, parts=parts)


class VersionOut(BaseModel):
    id: int
    project_id: int
    prompt: str
    code: str | None
    ok: bool
    error: str | None
    volume: float | None
    bbox: tuple[float, float, float] | None
    created_at: str
    parameters: dict = {}
    parent_version_id: int | None = None
    # UI narration: the active plan step this checkpoint was written
    # under (1-based), or null when no plan was active. Lets the UI narrate
    # "rolled back to step N". Purely additive — null for legacy/no-plan rows.
    plan_step: int | None = None
    # Whether this version was built as an assembly.
    built_as_assembly: bool = False
    artifacts: list[ArtifactOut] = []
    parts: list[PartOut] = []
    # The parts of a version kept in solids, which keeps a file of each distinct
    # solid and none of any part: ``parts`` lists files, so it cannot list them.
    # Each says the ``solid`` it places and its ``location``. Left out of a
    # version that is not kept in solids, of an unverified one, and of every
    # version in a project's list, where a kit's hundreds of parts would be
    # sent once for each of its versions: one version's own route sends them.
    # The first ``MOST_KEPT_PARTS_LISTED`` of them, with ``kept_parts_total``
    # how many there are: the rest are read from the ``kept-parts`` route.
    kept_parts: list[PartOut] | None = None
    kept_parts_total: int | None = None
    # How many parts the model is in, counted from its build's names and every
    # part kind's files. ``parts`` lists only the parts some file is kept for,
    # so it cannot count a part its build named that no file holds.
    parts_held: int = 0
    # Set on a version of an item imported before imports were rebuilt, and on
    # one marked as a copy an earlier release made of such an item: its files
    # are the package's own and are served only from the preview route.
    # Its volume and box are then the package's claims, and are not sent as if
    # they had been measured.
    unverified: bool = False
    # Set on a version a change to its tree of nodes wrote: its code is its
    # parent's, so it is changed only by node edits, never as a whole script.
    from_tree: bool = False

    @model_serializer(mode="wrap")
    def _kept_parts_only_where_kept(self, handler):
        sent = handler(self)
        if self.kept_parts is None:
            sent.pop("kept_parts", None)
            sent.pop("kept_parts_total", None)
        return sent

    @classmethod
    def of(
        cls,
        v: ScriptVersion,
        artifacts: list[Artifact] | None = None,
        *,
        unverified: bool,
        in_a_list: bool = False,
    ) -> VersionOut:
        """The payload of ``v``. ``unverified`` has no default, so no route that
        sends a version can leave a preview's sizes in by forgetting to ask.
        ``in_a_list`` leaves out the parts of a version kept in solids."""
        parts = _parts_of(v, artifacts or [])
        kept = None if unverified or in_a_list else _kept_parts_of(v, artifacts or [], parts)
        return cls(
            id=v.id,
            project_id=v.project_id,
            prompt=v.prompt,
            code=v.code,
            ok=v.ok,
            error=served_error(v.error),
            volume=None if unverified else v.volume,
            bbox=None if unverified else v.bbox,
            created_at=v.created_at,
            parameters=_servable(v.parameters),
            parent_version_id=v.parent_version_id,
            plan_step=v.plan_step,
            built_as_assembly=v.built_as_assembly,
            artifacts=[ArtifactOut.of(a) for a in (artifacts or [])],
            parts=parts,
            kept_parts=None if kept is None else kept[0],
            kept_parts_total=None if kept is None else kept[1],
            parts_held=parts_held(v.parts, [a.kind for a in artifacts or []]),
            unverified=unverified,
            from_tree=v.from_tree,
        )
