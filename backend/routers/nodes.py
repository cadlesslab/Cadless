"""A version's tree of nodes, read and changed by route.

A node is addressed by its path from the version's root (``nacelle[2]/fan``);
the empty path is the root, which the suffixed routes are also mounted for with
no path at all. Reads follow the version's read rules. Every change writes a
new version with a new root key, made current, as a chat edit does; the version
changed is left as it was.

A change answers with its body where it ends within a short wait, and otherwise
with a 202 naming a job that goes on to it (:mod:`backend.node_jobs`).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, Response
from pydantic import AfterValidator, BaseModel, Field

from backend import node_edits
from backend.assembly import AssemblyFindingsOut
from backend.catalog_state import is_unverified
from backend.deps import get_principal, get_store
from backend.node_jobs import JOB_ANSWER, NOT_STORED, answered_or_job, read_job
from backend.schemas import VersionOut
from cadless.assembly_tree import MAX_DEPTH, NAME_MAX
from cadless.catalog.rebuild import MOST_CODE_BYTES
from cadless.identity import Principal
from cadless.node_tree import HERE, described, locate, node_at
from cadless.scoped_store import ScopedStore

router = APIRouter(tags=["nodes"])


#: A colour: red, green, blue and alpha, each from 0 to 1.
Colour = list[float]

#: The most params a request may set, and the most bytes of one text value: a
#: leaf's params are a handful of numbers and names, and each is keyed and sent.
MOST_PARAMS = 64
MOST_PARAM_BYTES = 4096
MOST_PARAM_NAME = 64


def _bounded(params: dict[str, Any] | None) -> dict[str, Any] | None:
    if params is None:
        return None
    if len(params) > MOST_PARAMS:
        raise ValueError(f"at most {MOST_PARAMS} params are set at once")
    for name, value in params.items():
        if len(name) > MOST_PARAM_NAME:
            raise ValueError(f"a param's name is past {MOST_PARAM_NAME} characters")
        if (
            isinstance(value, str)
            and len(value.encode("utf-8", "surrogatepass")) > MOST_PARAM_BYTES
        ):
            raise ValueError(f"the param {name!r} is past {MOST_PARAM_BYTES} bytes")
    return params


Params = Annotated[dict[str, int | float | str | bool], AfterValidator(_bounded)]

#: The longest path to a node: a segment a name, or one written ``name[n]``, and
#: its slash, for each level a tree may nest.
MOST_PATH = (NAME_MAX + 8) * (MAX_DEPTH + 1)


class TreeOut(BaseModel):
    root_key: str | None
    tree: dict[str, Any]


class PlacementRequest(BaseModel):
    """What to change of a member's placement; what is not given is kept."""

    at: list[float] | None = Field(default=None, min_length=7, max_length=7)
    color: Colour | None = Field(default=None, min_length=4, max_length=4)
    #: Takes the member's colour away, so it shows the colour of what holds it.
    uncolored: bool = False


class ReparametrizeRequest(BaseModel):
    params: Params


class MemberRequest(BaseModel):
    """A member to add: a copy of a node of the same tree, or a new leaf's recipe."""

    name: str = Field(min_length=1, max_length=NAME_MAX)
    at: list[float] = Field(default=list(HERE), min_length=7, max_length=7)
    color: Colour | None = Field(default=None, min_length=4, max_length=4)
    copy_of: str | None = Field(default=None, max_length=MOST_PATH)
    recipe: str | None = Field(default=None, max_length=MOST_CODE_BYTES)
    params: Params | None = None


class SplitRequest(BaseModel):
    """A seam: the plane through ``origin`` facing ``normal``, the halves going together
    along ``insert_along`` (one of the six axis directions) with ``clearance`` mm."""

    origin: list[float] = Field(min_length=3, max_length=3)
    normal: list[float] = Field(min_length=3, max_length=3)
    insert_along: list[int] = Field(min_length=3, max_length=3)
    clearance: float


class ChangeResponse(BaseModel):
    """The version a change wrote, its tree, and whether each leaf was read or built.

    ``assembly_findings`` is what the assembly check found wrong with the build,
    or ``None`` where it found nothing.
    """

    version: VersionOut
    root_key: str | None
    tree: dict[str, Any]
    solids: list[dict[str, Any]]
    assembly_findings: AssemblyFindingsOut | None = None
    #: Why the version's script was kept as it was rather than rewritten to hold
    #: the change, or ``None`` where it holds it. The version is then marked
    #: ``from_tree``: it is changed by node edits, not re-run as a script.
    script_kept: str | None = None


async def _answer(store: ScopedStore, changed: node_edits.Changed) -> ChangeResponse:
    version = changed.version
    return ChangeResponse(
        version=VersionOut.of(
            version,
            await store.list_artifacts(version.id),
            unverified=await is_unverified(store, version),
        ),
        root_key=version.root_key,
        tree=described(changed.tree),
        solids=changed.solids,
        assembly_findings=changed.assembly_findings,
        script_kept=changed.script_kept,
    )


@router.get("/versions/jobs/{job_id}")
async def change_job(
    request: Request,
    response: Response,
    job_id: str,
    principal: Principal = Depends(get_principal),
) -> dict[str, Any]:
    """What a change that answered 202 has come to.

    ``state`` is ``pending``; ``done``, with ``result`` the body the change's
    route answers with; or ``refused``, with the ``status`` and ``detail`` that
    route would have answered, and ``retry_after`` where that answer said when
    asking again may work. Readable only by the principal that started it, and
    never stored by a cache.
    """
    view = read_job(request, principal.key, job_id)
    response.headers.update(NOT_STORED)
    return view


@router.get("/versions/{version_id}/nodes", response_model=TreeOut)
async def get_tree(version_id: int, store: ScopedStore = Depends(get_store)):
    with node_edits.answered():
        version, tree = await node_edits.read_tree(store, version_id)
    return TreeOut(root_key=version.root_key, tree=described(tree))


@router.post(
    "/versions/{version_id}/nodes/reparametrize",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
@router.post(
    "/versions/{version_id}/nodes/{path:path}/reparametrize",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
async def reparametrize_node(
    request: Request,
    version_id: int,
    body: ReparametrizeRequest,
    path: str = "",
    store: ScopedStore = Depends(get_store),
):
    """Build the leaf ``path`` names with other params: only that leaf is built again."""

    async def change() -> ChangeResponse:
        return await _answer(
            store, await node_edits.reparametrize(store, version_id, path, body.params)
        )

    return await answered_or_job(request, store, change)


@router.post(
    "/versions/{version_id}/nodes/members",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
@router.post(
    "/versions/{version_id}/nodes/{path:path}/members",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
async def add_member(
    request: Request,
    version_id: int,
    body: MemberRequest,
    path: str = "",
    store: ScopedStore = Depends(get_store),
):

    async def change() -> ChangeResponse:
        changed = await node_edits.add_member(
            store,
            version_id,
            path,
            name=body.name,
            at=body.at,
            color=None if body.color is None else tuple(body.color),
            copy_of=body.copy_of,
            recipe=body.recipe,
            params=body.params,
        )
        return await _answer(store, changed)

    return await answered_or_job(request, store, change)


@router.post(
    "/versions/{version_id}/nodes/split",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
@router.post(
    "/versions/{version_id}/nodes/{path:path}/split",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
async def split_node(
    request: Request,
    version_id: int,
    body: SplitRequest,
    path: str = "",
    store: ScopedStore = Depends(get_store),
):
    """Cut the leaf ``path`` names at a seam into two members: only the halves are built."""

    async def change() -> ChangeResponse:
        changed = await node_edits.split_leaf(
            store,
            version_id,
            path,
            origin=body.origin,
            normal=body.normal,
            insert_along=body.insert_along,
            clearance=body.clearance,
        )
        return await _answer(store, changed)

    return await answered_or_job(request, store, change)


@router.get("/versions/{version_id}/nodes/{path:path}")
async def get_node(version_id: int, path: str, store: ScopedStore = Depends(get_store)):
    with node_edits.answered():
        _version, tree = await node_edits.read_tree(store, version_id)
        at = locate(tree, path)
        if not at:
            return described(tree)
        parent = node_at(tree, at[:-1])
        member = parent.members[at[-1]]  # type: ignore[union-attr]
        return described(member.node, name=member.name, member=member)


@router.patch(
    "/versions/{version_id}/nodes/{path:path}",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
async def place_node(
    request: Request,
    version_id: int,
    path: str,
    body: PlacementRequest,
    store: ScopedStore = Depends(get_store),
):
    """Move or recolour the member ``path`` names: no leaf is built again."""

    async def change() -> ChangeResponse:
        changed = await node_edits.move(
            store,
            version_id,
            path,
            at=body.at,
            color=None if body.color is None else tuple(body.color),
            uncolored=body.uncolored,
        )
        return await _answer(store, changed)

    return await answered_or_job(request, store, change)


@router.delete(
    "/versions/{version_id}/nodes/{path:path}",
    response_model=ChangeResponse,
    responses=JOB_ANSWER,
)
async def remove_node(
    request: Request, version_id: int, path: str, store: ScopedStore = Depends(get_store)
):
    async def change() -> ChangeResponse:
        return await _answer(store, await node_edits.remove_member(store, version_id, path))

    return await answered_or_job(request, store, change)
