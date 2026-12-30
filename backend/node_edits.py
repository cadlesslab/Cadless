"""Reading and changing a version's tree of nodes.

A change reads the version's tree from its root key, makes the change in memory
(:mod:`cadless.node_tree`), and builds the changed tree as a closure: each leaf
the store holds is read, not run, so only a leaf the change touched is built.
What it builds is a new version of the same project, made current as a chat
edit's is, written in one transaction with its tree re-keyed above its leaves
as its root. The version changed is never written.

Kept out of the router so that every caller of a change takes one path, and the
checks a change passes -- the version readable, not a catalog item's, built in
millimetres, writable before anything is keyed or built -- are made once, here.

``store`` is always the request's scoped view.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from fastapi import HTTPException

from backend import artifact_io
from backend.assembly import assembly_findings, assembly_spec_for
from backend.catalog_state import built_scale, reject_if_catalog
from backend.run_dir import made_run
from cadless.catalog import confined
from cadless.catalog.confined import ReadingBusy, flatten_closure, gated
from cadless.catalog.flatten import MOST_FLATTEN_SECONDS, FlattenRefused
from cadless.catalog.importer import CatalogImportUnavailable
from cadless.catalog.manifest import StepGeometry
from cadless.catalog.rebuild import MOST_CODE_BYTES
from cadless.closure import ClosureRefused
from cadless.config import settings
from cadless.identity import has_principal_resolver
from cadless.node_tree import (
    LeafNode,
    Member,
    MembersNode,
    Node,
    NodeConflict,
    NodeNotFound,
    NodeRefused,
    find,
    leaf_places,
    part_names,
    placed,
    rekeyed,
    reparametrized,
    same_tree,
    split,
    to_closure,
    with_member,
    without_member,
)
from cadless.node_turn import misses, path_at
from cadless.params import apply_param_overrides
from cadless.pipeline import judge_rebuilt
from cadless.scoped_store import ScopedStore
from cadless.solid_store import SolidRefused, SolidStore
from cadless.store import ScriptVersion

logger = logging.getLogger(__name__)


#: What a change is told where the machine had no turn free to write its script.
_BUSY_READING = (
    "This machine is busy reading other code, so the change was not made: nothing was "
    "written. Ask again shortly."
)

#: The same where the script could not be written for a reason that is this
#: machine's, not the tree's.
_NOT_WRITTEN = (
    "The change's script could not be written on this machine, so the change was not made: "
    "nothing was written."
)


class NodeBusy(Exception):
    """The machine is making or reading as much as it will at once; nothing was done."""


#: How many trees are changed at once, everybody's, by route or by a chat turn.
#: A change builds what it touched and then has the tree's script written
#: again, which for a kit of hundreds of recipes is a process of its own
#: reading every one of them for minutes. Every caller is counted, this
#: machine's own user with the rest, so it is the bound that holds on a build
#: that hosts nobody else.
MOST_EDITS_AT_ONCE = 2

#: How long, in seconds, a change waits for a place before it is refused, which
#: is also how long a refused one is told to wait before asking again. A wait
#: costs a connection; a short burst is absorbed rather than refused.
EDIT_WAIT_SECS = 5.0

#: What a change that found the machine stopping is refused with.
_STOPPING = "This machine is stopping, so nothing was changed."

#: What a change's work has besides its build and its script's writing: the
#: start of the process that writes the script, and the version's files and
#: rows written. A margin, in seconds, over clocks that are each exact.
_OTHER_WORK_SECS = 120.0

#: What a caller's every place being taken is refused with, where one caller
#: may hold fewer than there are: the change waited on is the caller's own.
_OWN_BUSY = (
    "As many changes of yours are being made as one caller may make at once here. "
    "Nothing was changed."
)


@dataclass
class Making:
    """A change being made, as whoever runs it and the change itself both see it.

    ``closing`` is the signal that the machine is stopping, so that the change
    writes nothing it has not begun to write. ``writing`` is set by the change
    at the moment it begins to write its version -- its row, then its files,
    then its being current: until then stopping it leaves nothing behind, and
    from then it is a few writes from done and is left to finish.
    """

    closing: asyncio.Event | None = None
    writing: bool = False


#: The change being made in this task, where whoever runs it wants to know.
making: ContextVar[Making | None] = ContextVar("making", default=None)


def most_places_of_one_caller() -> int:
    """How many of the places one caller may hold at once.

    One fewer than there are where callers are told apart, so that no one of
    them holds every place for the minutes a kit's change takes while the rest
    are refused. All of them on a build that tells no callers apart: its one
    principal is everybody, and a place kept back from it would be kept back
    from the only caller there is.
    """
    if has_principal_resolver():
        return max(1, MOST_EDITS_AT_ONCE - 1)
    return MOST_EDITS_AT_ONCE


def most_change_secs(config=None) -> float:
    """The longest a change's work can take by the clocks it runs on, in seconds:
    the wait for a place, the build and the storing of what it built, the wait
    for a turn at writing the script and that writing's wall clock, and
    :data:`_OTHER_WORK_SECS`. A change still going past it is one of those
    clocks failing, not a slow kit."""
    cfg = config or settings
    return (
        EDIT_WAIT_SECS
        + 2 * cfg.exec_timeout_secs
        + confined.MOST_WAIT_IN_A_REQUEST
        + confined.WALL_TO_CPU * MOST_FLATTEN_SECONDS
        + _OTHER_WORK_SECS
    )


@dataclass(eq=False)
class _Waiting:
    """A change waiting for a place: whose it is, and how to wake it."""

    owner: str
    loop: asyncio.AbstractEventLoop
    turn: asyncio.Future
    #: Set, with the place counted as its own, by whoever hands it the place.
    granted: bool = False


#: The changes holding a place now, and how many of them are each caller's.
#: Plain counts under a lock held for no longer than it takes to change them,
#: rather than a semaphore: a process can serve more than one event loop, and a
#: semaphore belongs to the first one that waits on it.
_holding = 0
_held_by: dict[str, int] = {}
#: The changes waiting for a place, the one that has waited longest first.
_waiting: list[_Waiting] = []
_places = threading.Lock()


def _hand_on() -> None:
    """Give each free place to the change that has waited longest among those
    whose caller may hold another. Called with :data:`_places` held."""
    global _holding  # noqa: PLW0603 - the one count every change shares
    most = most_places_of_one_caller()
    for waiter in list(_waiting):
        if _holding >= MOST_EDITS_AT_ONCE:
            return
        if _held_by.get(waiter.owner, 0) >= most:
            continue
        _waiting.remove(waiter)
        try:
            waiter.loop.call_soon_threadsafe(_woken, waiter.turn)
        except RuntimeError:
            # Its loop has closed: nobody is waiting there any more.
            continue
        waiter.granted = True
        _holding += 1
        _held_by[waiter.owner] = _held_by.get(waiter.owner, 0) + 1


def _woken(turn: asyncio.Future) -> None:
    if not turn.done():
        turn.set_result(None)


def _given_back(owner: str) -> None:
    global _holding  # noqa: PLW0603 - the one count every change shares
    with _places:
        _holding -= 1
        left = _held_by[owner] - 1
        if left:
            _held_by[owner] = left
        else:
            del _held_by[owner]
        _hand_on()


@asynccontextmanager
async def edit_place(owner: str, *, closing: asyncio.Event | None = None) -> AsyncIterator[None]:
    """A place at changing a tree, held for the block by the caller ``owner``.

    Places are handed out first come, first served, among the changes whose
    caller holds fewer than :func:`most_places_of_one_caller`: a caller at that
    bound waits while a later change of somebody else's takes the free place.

    Raises :class:`NodeBusy` where none came within :data:`EDIT_WAIT_SECS`, or
    ``closing`` was set first: nothing is read, gated or built without one.
    """
    loop = asyncio.get_running_loop()
    me = _Waiting(owner, loop, loop.create_future())
    with _places:
        _waiting.append(me)
        _hand_on()
    if not me.granted:
        stop = None if closing is None else asyncio.ensure_future(closing.wait())
        try:
            await asyncio.wait(
                [me.turn] if stop is None else [me.turn, stop],
                timeout=EDIT_WAIT_SECS,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            # Cancelled while it waited: a place handed over meanwhile goes back.
            with _places:
                took = me.granted
                if not took:
                    _waiting.remove(me)
            if took:
                _given_back(owner)
            raise
        finally:
            if stop is not None:
                stop.cancel()
        with _places:
            if not me.granted:
                _waiting.remove(me)
        if not me.granted:
            if closing is not None and closing.is_set():
                raise NodeBusy(_STOPPING)
            if own_places_taken(owner):
                raise NodeBusy(_OWN_BUSY)
            raise NodeBusy("This machine is already making as many changes as it will at once.")
    try:
        yield
    finally:
        _given_back(owner)


def own_places_taken(owner: str) -> bool:
    """Whether ``owner`` is kept waiting by its own changes rather than by the
    machine's: it holds every place one caller may, and that is fewer than
    there are."""
    most = most_places_of_one_caller()
    return most < MOST_EDITS_AT_ONCE and _held_by.get(owner, 0) >= most


def _unless_stopping() -> None:
    """Refuse the change being made in this task once its machine is stopping."""
    change = making.get()
    if change is not None and change.closing is not None and change.closing.is_set():
        raise NodeBusy(_STOPPING)


def _begin_writing() -> None:
    """Refuse the change once its machine is stopping, and otherwise mark it as
    writing: in one step, with no await between, so whoever runs it sees either
    a change that wrote nothing or one to be left to finish."""
    _unless_stopping()
    change = making.get()
    if change is not None:
        change.writing = True


class BuildFailed(Exception):
    """The changed tree was built and failed, or was refused as built; nothing was written."""

    def __init__(self, error: str, *, unavailable: bool = False) -> None:
        super().__init__(error)
        self.unavailable = unavailable


@dataclass(frozen=True)
class Changed:
    """The version a change wrote, its tree keyed, what became of each leaf, and what the check found."""

    version: ScriptVersion
    tree: Node
    solids: list[dict]
    assembly_findings: dict | None = None
    #: Why the version's script does not hold the change, where it could not be
    #: written as one script: the version is then changed by node edits alone.
    script_kept: str | None = None


async def read_tree(store: ScopedStore, version_id: int) -> tuple[ScriptVersion, Node]:
    """The version ``version_id`` and its tree, on the version's read rules.

    Raises :class:`NodeNotFound` where this owner cannot read the version, or
    where a node under its root is gone, and :class:`NodeConflict` where the
    version records no tree.
    """
    version = await store.get_version(version_id)
    if version is None:
        raise NodeNotFound("version not found")
    try:
        tree = await store.version_tree(version_id)
    except LookupError as gone:
        raise NodeNotFound(str(gone)) from None
    if tree is None:
        raise NodeConflict("this version records no tree of nodes")
    return version, tree


async def change(
    store: ScopedStore,
    version_id: int,
    edit: Callable[[Node], Node],
    *,
    action: str,
    unchanged: bool = False,
) -> Changed:
    """Make ``edit`` to the tree of ``version_id``, build it, and write it as a new version.

    ``action`` completes the catalog refusal's "Clone the item to ...".
    ``unchanged`` lets the edit leave the tree as it is, as a re-run does; any
    other edit that does is refused, since it would write a version that is
    its parent again. A tree left as it was keeps the version's script, params
    and mark, which hold it as they did; and it is made the project's current
    version only where the version re-run was, as a re-run in place left the
    current version alone. Every other change is made current, as a chat
    edit is.

    Each members node of the version written is then given its merged coarse
    mesh, as a kept build's are, where it has none yet.

    The tree is built at the version's build scale, as its script is: its
    stored solids are in its script's units, and its files are written in
    millimetres, so a version written in inches or metres is changed and stays
    at its scale.

    Raises :class:`NodeNotFound`, :class:`NodeRefused` or :class:`NodeConflict`
    as reading the tree and making the edit do, and :class:`NodeConflict` where
    the scale the version's script is built at cannot be told;
    :class:`ClosureRefused` where the changed tree cannot be built as it stands;
    :class:`BuildFailed` where it was built and failed, or the assembly check
    refused it, or no worker could build it; and the catalog's 403. Each of
    them before anything is written.
    """
    version, tree = await read_tree(store, version_id)
    await reject_if_catalog(store, version.project_id, action)
    project = await store.get_project(version.project_id)
    scale = await built_scale(store, project, version) if project is not None else None
    if scale is None:
        raise NodeConflict(
            "the scale this model's script is built at cannot be told, and a node edit "
            "writes its files at that scale: it is not changed by node edits"
        )
    made = edit(tree)
    if not unchanged and same_tree(made, tree):
        raise NodeRefused("the change leaves the tree as it is, so nothing was written")
    return await write_tree(
        store,
        version.project_id,
        made,
        parent=version,
        was=tree,
        prompt=version.prompt,
        built_as_assembly=version.built_as_assembly,
        unchanged=unchanged,
        scale=scale,
    )


async def write_tree(
    store: ScopedStore,
    project_id: int,
    made: Node,
    *,
    parent: ScriptVersion | None,
    prompt: str,
    built_as_assembly: bool,
    was: Node | None = None,
    unchanged: bool = False,
    envelopes: Mapping[tuple[int, ...], tuple[float, float, float]] | None = None,
    scale: float = 1.0,
) -> Changed:
    """Build ``made`` as a closure and write it as a new version of ``project_id``.

    ``scale`` takes the units its leaves are built in to millimetres: the files
    are written at it, and the version records it as its build scale, so its
    leaves, stored at 1, keep their units. A version with no parent is built
    at 1, as the node tools write recipes in millimetres.

    ``parent`` is the version it changes (``None`` for a project with none yet)
    and ``was`` that version's tree, where it records one. Each leaf the store
    holds is read, not built; the build is held to the assembly check where
    ``built_as_assembly`` asks for it, and to ``envelopes`` (each leaf's, by its
    place); the tree is re-keyed above its leaves and recorded with the version.
    A tree left as ``was``, its steps aside, keeps the parent's script, params
    and mark; any other's script is as :func:`_script_of` writes it. Made current, except
    where ``unchanged`` and the parent was not current.

    Raises :class:`NodeNotFound` where this owner may not write the parent or
    the project, :class:`ClosureRefused` where the tree cannot be built as it
    stands, :class:`BuildFailed` where it was built and failed, the assembly
    check refused it, or no worker could build it, and :class:`NodeConflict`
    where the version could not be written; each before anything is written.
    """
    _unless_stopping()
    project = await store.get_project(project_id)
    sent = to_closure(made)
    spec = await assembly_spec_for(built_as_assembly)
    with made_run(store.artifacts_dir) as staging:
        try:
            if parent is not None:
                res = await store.build_version_tree(
                    parent.id,
                    sent.items,
                    sent.root,
                    solids=SolidStore.for_settings(),
                    export_dir=str(staging),
                    scale=scale,
                )
            else:
                res = await store.build_project_tree(
                    project_id,
                    sent.items,
                    sent.root,
                    solids=SolidStore.for_settings(),
                    export_dir=str(staging),
                )
        except LookupError:
            # Readable but not writable: nothing was keyed or built for it.
            raise NodeNotFound("version not found" if parent else "project not found") from None
        except ClosureRefused as refused:
            raise ClosureRefused(sent.told(str(refused))) from None
        if not res.ok:
            raise _failed(res)
        verdict, refusal = judge_rebuilt(res, spec)
        if refusal is not None:
            raise BuildFailed(refusal)
        places = list(leaf_places(made))
        instances = res.instances or []
        if len(instances) != len(places):
            raise BuildFailed("the build did not place each leaf of the tree once")
        unstored = [entry for entry in res.solids or [] if entry.get("error")]
        if unstored:
            # Logged, not answered: what the store said can name its paths.
            logger.warning("a node edit's leaves were not kept: %r", unstored)
            raise BuildFailed(
                "a leaf was built but not kept, so the tree has no key: " + _keys(unstored)
            )
        built = {at: placed_as["solid"] for at, placed_as in zip(places, instances, strict=True)}
        missed = await _past_envelopes(made, built, envelopes or {})
        if missed:
            raise BuildFailed("; ".join(missed))
        keyed = rekeyed(made, built)
        kept: list[str] = []
        # A tree that differs from the one it changes in its steps alone builds
        # what that one did: its script, params and mark hold it as they did.
        if parent is not None and was is not None and same_tree(made, was, steps=False):
            code, parameters, from_tree = parent.code, parent.parameters, parent.from_tree
        else:
            # Off the loop: the script is gated leaf by leaf and whole, which a
            # tree of many leaves takes seconds over.
            try:
                code, parameters, from_tree = await asyncio.to_thread(
                    _script_of,
                    parent,
                    made,
                    was,
                    scale=scale if parent is not None else 1.0,
                    kept=kept,
                    owner=store.principal.key,
                )
            except ReadingBusy as busy:
                # No turn at reading the tree's recipes: nothing is written,
                # least of all a version marked as one no script can hold.
                raise NodeBusy(_BUSY_READING) from busy
            except CatalogImportUnavailable as unread:
                raise BuildFailed(_NOT_WRITTEN, unavailable=True) from unread
        # Filed in millimetres, as every other writer of a version files its size:
        # a build measures in the script's units.
        filed_scale = scale if parent is not None else 1.0
        measured = StepGeometry(volume=res.volume, bbox=res.bbox).in_millimetres(filed_scale)
        # The last point at which nothing is written: from here the version's
        # row, its files and its being current are written one after another.
        _begin_writing()
        try:
            written = await store.add_version(
                project_id,
                prompt,
                code,
                True,
                None,
                measured.volume,
                measured.bbox,
                parameters=parameters,
                parent_version_id=None if parent is None else parent.id,
                built_as_assembly=built_as_assembly,
                parts=_listed(res.parts, made),
                export_scale=filed_scale,
                from_tree=from_tree,
                tree=keyed,
            )
        except LookupError as gone:
            raise NodeConflict(f"nothing was written: {gone}") from None
        await artifact_io.copy_and_register(store, written.id, staging)
    if (
        not unchanged
        or parent is None
        or (project is not None and project.current_version_id == parent.id)
    ):
        await store.set_current_version(project_id, written.id)
    await store.merge_version_meshes(written.id, SolidStore.for_settings())
    return Changed(
        await store.get_version(written.id) or written,
        keyed.root,
        list(res.solids or []),
        assembly_findings(verdict),
        kept[0] if kept else None,
    )


async def _past_envelopes(
    made: Node,
    built: Mapping[tuple[int, ...], str],
    envelopes: Mapping[tuple[int, ...], tuple[float, float, float]],
) -> list[str]:
    """Each leaf whose stored solid is past the envelope given for its place, as a sentence.

    Read from what the store measured of each built solid, so no tree is written
    with a leaf that misses its interface, whatever was said of it before. A
    solid whose measurement cannot be read is a miss: it cannot be shown to fit.
    Read off the loop, as the store reads from disk. Raises :class:`BuildFailed`
    where the store refuses a measurement.
    """
    solids = SolidStore.for_settings()
    found = []
    for at, sides in envelopes.items():
        key = built.get(at)
        try:
            measured = None if key is None else await asyncio.to_thread(solids.measured, key)
        except SolidRefused as refused:
            raise BuildFailed(f"{_place_name(made, at)}: {refused}") from refused
        missed = (
            "its size cannot be read"
            if measured is None
            else misses(tuple(measured.bbox), tuple(sides))  # type: ignore[arg-type]
        )
        if missed is not None:
            found.append(f"{_place_name(made, at)}: misses its interface: {missed}")
    return found


def _place_name(root: Node, at: tuple[int, ...]) -> str:
    return path_at(root, at) or "the root"


def _keys(entries: list[dict]) -> str:
    """The leaves ``entries`` name, by the start of each key."""
    shown = ", ".join(entry["key"][:12] for entry in entries[:3])
    return shown + (f" and {len(entries) - 3} more" if len(entries) > 3 else "")


def _failed(res) -> BuildFailed:
    """What a build that failed is answered with: never the build's own words.

    A worker's or the store's error can name paths on this machine, so it is
    logged, and the answer says only how the build failed and at which leaves.
    """
    logger.warning("a node edit's build failed: %s", res.error)
    if res.unavailable:
        return BuildFailed("no worker could build the change", unavailable=True)
    if res.timed_out:
        return BuildFailed("the build ran out of time")
    failed = [entry for entry in res.solids or [] if entry.get("error")]
    return BuildFailed("the build failed" + (" at the leaves " + _keys(failed) if failed else ""))


def _script_of(
    version: ScriptVersion | None,
    made: Node,
    was: Node | None,
    *,
    scale: float = 1.0,
    kept: list[str] | None = None,
    owner: object = None,
) -> tuple[str | None, dict, bool]:
    """The script, parameters and mark of the version that writes ``made`` over ``version``.

    A tree that is one leaf with a recipe of its own is that recipe with its
    params, so its script holds it unmarked: the version's script with those
    params written over its own where the recipe is the one ``was`` held, and
    otherwise the leaf's own recipe, rewritten since, with its params. A tree of
    members is its flattened script (:func:`~cadless.catalog.flatten.flatten_closure`),
    unmarked, its params that script's literal: so a version written by a node
    edit is read, re-run and edited as a script, as any other is.

    A solid of a recipe that builds several is written as the whole recipe,
    the solid taken out of it at the place its build first put it, where the
    store recorded that place. A tree no one script can hold -- one placing
    such a solid whose place was never recorded, or one of such solids built at
    another ``scale`` than 1, which this writer leaves to the tree rather than
    write a script for at a scale, or one whose script would be past its cap or
    refused by the gate -- keeps the version's script (none, without a version), which then
    does not hold the change, and is marked so it is changed only by node edits.
    Why a tree of members was not written is added to ``kept``, where given.

    Only what the tree is keeps the script. Raises
    :class:`~cadless.catalog.confined.ReadingBusy` where the script's writing
    had no turn, and :class:`~cadless.catalog.importer.CatalogImportUnavailable`
    where it failed: the tree may well be one a script holds, and marking its
    version otherwise would refuse it every later re-run and edit of its script.

    The members' script is written in a confined process
    (:func:`cadless.catalog.confined.flatten_closure`): it reads every recipe of
    the tree, which this process then never parses. ``owner`` is whose change
    it is, by which that reading takes its turn among other callers'.
    """
    if isinstance(made, LeafNode) and made.part is None and made.recipe is not None:
        kept = (
            version is not None
            and version.code
            and not version.from_tree
            and isinstance(was, LeafNode)
            and was.recipe == made.recipe
        )
        base = version.code if kept else made.recipe
        try:
            code = apply_param_overrides(base, dict(made.params))
        except ValueError:
            # A literal that cannot take these params as written: the script is
            # kept as it is, and marked, as any other tree's is.
            code = None
        if code is not None:
            held = {**version.parameters} if kept and version is not None else {}
            return code, {**held, **made.params}, False
    if isinstance(made, MembersNode):
        sent = to_closure(made)
        try:
            if sent.parts and scale != 1.0:
                # Not written at a scale yet: a scope this writer keeps, not
                # something a script could not hold.
                raise FlattenRefused(
                    "a member is one solid of a recipe built at another scale than 1, "
                    "which is kept as a tree rather than written as a script"
                )
            flat = flatten_closure(sent.items, sent.root, sent.parts, owner=owner)
        except FlattenRefused as refused:
            why = sent.told(str(refused))
            logger.info("a node edit's tree is not written as one script: %s", why)
            if kept is not None:
                kept.append(why)
        else:
            return flat.code, dict(flat.params), False
    if version is None:
        return None, {}, True
    return version.code, version.parameters, True


def _listed(parts: list[dict] | None, made: Node) -> list[dict] | None:
    """The build's part list, each part named as its member is, or ``None`` for a lone leaf.

    A build names a part as it was sent, and two members of one name are sent
    apart; the list says what the tree names them.
    """
    if isinstance(made, LeafNode) or parts is None:
        return None
    names = part_names(made)
    if len(names) != len(parts):
        return parts
    return [
        {**part, "name": name, "path": path}
        for part, (name, path) in zip(parts, names, strict=True)
    ]


async def move(
    store: ScopedStore,
    version_id: int,
    path: str,
    *,
    at: object = None,
    color: tuple[float, ...] | None = None,
    uncolored: bool = False,
) -> Changed:
    """Place the member ``path`` names at ``at``, coloured ``color``; what is not given is kept."""
    return await change(
        store,
        version_id,
        lambda tree: placed(tree, path, at=at, color=color, uncolored=uncolored),
        action="move its members",
    )


async def reparametrize(
    store: ScopedStore, version_id: int, path: str, params: Mapping[str, object]
) -> Changed:
    """Build the leaf ``path`` names with ``params`` over its own: only it is built again."""
    return await change(
        store,
        version_id,
        lambda tree: reparametrized(tree, path, params),
        action="edit its parameters",
    )


async def rerun(store: ScopedStore, version_id: int) -> Changed:
    """Build the version's tree as it is: a leaf the store no longer holds is built again."""
    return await change(
        store, version_id, lambda tree: tree, action="re-run its code", unchanged=True
    )


async def add_member(
    store: ScopedStore,
    version_id: int,
    path: str,
    *,
    name: str,
    at: object,
    color: tuple[float, ...] | None = None,
    copy_of: str | None = None,
    recipe: str | None = None,
    params: Mapping[str, object] | None = None,
) -> Changed:
    """Add a member named ``name`` to the members node ``path`` names, at ``at``.

    It places either the node ``copy_of`` names in the same tree, or a new leaf
    built from ``recipe`` with ``params``, held to the code gate a script is.
    Never a node by key alone: a key could name another owner's node, whose
    recipe the tree would then show.

    Raises :class:`NodeRefused` where both or neither are given, or where the
    recipe does not pass the gate, before anything is built; and
    :class:`NodeNotFound` for a version this owner cannot read, before the
    recipe is read at all.
    """
    if (copy_of is None) == (recipe is None):
        raise NodeRefused("a member places a copy of a node of this tree or a recipe: give one")
    if recipe is not None:
        if len(recipe.encode("utf-8", "surrogatepass")) > MOST_CODE_BYTES:
            raise NodeRefused(f"the recipe is past {MOST_CODE_BYTES} bytes")
        # What costs nothing is refused first: gating a recipe at the cap
        # takes seconds, and a caller naming no version of its own is owed none.
        await read_tree(store, version_id)
        # In a process of its own, and so off the loop: a parse holds the
        # interpreter for as long as it runs, whichever thread it runs in.
        try:
            verdict = await asyncio.to_thread(gated, recipe, owner=store.principal.key)
        except ReadingBusy as busy:
            raise NodeBusy(str(busy)) from None
        except CatalogImportUnavailable as unread:
            raise BuildFailed(str(unread), unavailable=True) from None
        if not verdict.ok:
            raise NodeRefused("the recipe was refused: " + "; ".join(verdict.reasons))

    def edit(tree: Node) -> Node:
        if copy_of is not None:
            node = find(tree, copy_of)
        else:
            node = LeafNode(None, recipe, dict(params or {}))
        return with_member(tree, path, Member(name, node, at, color))  # type: ignore[arg-type]

    return await change(store, version_id, edit, action="add a member")


async def split_leaf(
    store: ScopedStore,
    version_id: int,
    path: str,
    *,
    origin: object,
    normal: object,
    insert_along: object,
    clearance: object,
) -> Changed:
    """Cut the leaf ``path`` names at a seam into two members, each built as a leaf of its own.

    As :func:`cadless.node_tree.split` makes the change; the halves are then
    built and checked as any other change's members are.
    """
    return await change(
        store,
        version_id,
        lambda tree: split(
            tree,
            path,
            origin=origin,
            normal=normal,
            insert_along=insert_along,
            clearance=clearance,
        ),
        action="cut it at a seam",
    )


async def remove_member(store: ScopedStore, version_id: int, path: str) -> Changed:
    """Remove the member ``path`` names."""
    return await change(
        store, version_id, lambda tree: without_member(tree, path), action="remove a member"
    )


@contextmanager
def answered() -> Iterator[None]:
    """Answer what a read or a change of a tree refuses with the status that says why."""
    try:
        yield
    except NodeNotFound as gone:
        raise HTTPException(status_code=404, detail=str(gone)) from None
    except (NodeRefused, ClosureRefused) as refused:
        raise HTTPException(status_code=400, detail=str(refused)) from None
    except NodeConflict as conflict:
        raise HTTPException(status_code=409, detail=str(conflict)) from None
    except NodeBusy as busy:
        raise HTTPException(
            status_code=503,
            detail=str(busy),
            headers={"Retry-After": str(max(1, round(EDIT_WAIT_SECS)))},
        ) from None
    except BuildFailed as failed:
        status = 503 if failed.unavailable else 422
        raise HTTPException(status_code=status, detail=str(failed)) from None
