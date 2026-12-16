"""The schema-2 item: one kind of item, whose body is one solid or other items placed.

A schema-1 manifest is a ladder of steps, each a whole script. A schema-2 item is
a node of a tree: its body is either a recipe that builds one solid
(:class:`SolidBody`) or members, each a reference to another item by its key and
where that item is placed (:class:`MembersBody`). Its key is the item key of
:mod:`cadless.item_key` over the document as written, so a member's key is part
of its parent's and an edit anywhere below moves every key above it.

Read here and nowhere else, so a package and a directory on disk are refused
for the same things:

- **The key is recomputed, never taken.** A document whose ``key`` is not the
  item key of the rest of it is refused.
- **The recipe is in the document.** ``SolidBody.recipe`` is the recipe's source
  text, not a file name, so the key covers the recipe exactly as written; a file
  written beside the document is only a copy of it and has to match byte for byte.
- **Millimetres only.** The key library keys leaves in millimetres, so an item
  stating another unit is refused. Nothing converts one.
- **One placement, one key.** Every pose is written in the one form
  :func:`~cadless.item_key.canonical_pose` gives, so two documents placing an
  item the same way cannot key apart by how they spelled the pose.
- **Member names are path-safe and unique.** A name is a segment of the path a
  member is addressed by, so it holds no ``/``, ``[``, ``]``, whitespace or
  ``..``. The copies of a pattern are named ``<name>[<n>]``, which no member name
  can spell, so a copy's name never meets a member's.
- **An offer is a member path and a feature**, never one string to split, and so
  is each end of a joint.
- **Nothing unknown, nothing coerced.** A field the schema does not define is
  refused rather than carried: it would be keyed, and so trusted, without being
  understood. A value of the wrong JSON type is refused rather than converted,
  since the key is over the value as written.
- **Bounded.** Each list and map an item holds has a cap (a pose and a triple have
  a fixed length), so reading one costs at most what the caps allow, and each
  check over them is linear.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from cadless.assembly_tree import NAME_MAX, readable
from cadless.catalog.domains import find_domain
from cadless.catalog.pack import KEY_SHAPE
from cadless.item_key import (
    PARAM_TYPES,
    ItemKeyError,
    canonical_pose,
    canonical_recipe,
    item_key,
    typed_params,
)
from cadless.params import extract_params

SCHEMA_VERSION = 2

#: The one unit a schema-2 item may state: the unit the key library keys leaves in.
UNITS = "mm"

#: A member name: letters, digits, ``_``, ``-`` and ``.``, and never ``..``.
_MEMBER_NAME = re.compile(r"[A-Za-z0-9_.-]+\Z")
_TRAVERSAL = ".."

#: The numbers of a pose (x, y, z, qx, qy, qz, qw), of a release heading and of
#: an envelope.
_POSE_LENGTH = 7
_TRIPLE_LENGTH = 3

#: The most of each list one item holds. Far past any item a person builds; what
#: they bound is what reading one item costs, which a document could otherwise
#: make as large as the bytes it may hold allow.
MOST_MEMBERS = 1024
MOST_PATTERN_COPIES = 1024
MOST_FEATURES = 256
MOST_OFFERS = 256
MOST_STEPS = 256
MOST_JOINTS = 1024
MOST_PARAMS = 256
MOST_SIZES = 64
MOST_STEP_NAMES = 2048
MOST_PATH_DEPTH = 64


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def copy_name(name: str, index: int) -> str:
    """The name of copy ``index`` (from 0) of the pattern placed as ``name``.

    Brackets are refused in a member name, so no member can be named this.
    """
    return f"{name}[{index}]"


def _member_name(name: str) -> str:
    if not _MEMBER_NAME.match(name) or _TRAVERSAL in name or name == "." or len(name) > NAME_MAX:
        raise ValueError(
            f"member name {name!r} is not path-safe: 1 to {NAME_MAX} letters, digits, "
            "'_', '-' or '.', and no '..'"
        )
    return name


def _key(key: str) -> str:
    if not KEY_SHAPE.match(key):
        raise ValueError(f"{key!r} is not a key: 64 lowercase hex digits")
    return key


def _canonical(pose: list[float]) -> list[float]:
    """``pose``, once it is the form :func:`canonical_pose` gives it."""
    try:
        canonical = list(canonical_pose(pose))
    except ItemKeyError as exc:
        raise ValueError(f"pose {pose!r} is not one an item can be placed by: {exc}") from exc
    if pose != canonical:
        raise ValueError(
            f"pose {pose!r} is not in its canonical form {canonical!r}; a placement is "
            "written in that form so that it has one key"
        )
    return pose


def _finite(values: list[float]) -> list[float]:
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{values!r} holds a number that is not finite")
    return values


def _unique(names: Iterable[str], what: str) -> None:
    twice = sorted(name for name, count in Counter(names).items() if count > 1)
    if twice:
        raise ValueError(f"{what} must be unique; {twice} are not")


Key = Annotated[str, AfterValidator(_key)]
Pose = Annotated[
    list[float],
    Field(min_length=_POSE_LENGTH, max_length=_POSE_LENGTH),
    AfterValidator(_canonical),
]
Triple = Annotated[
    list[float],
    Field(min_length=_TRIPLE_LENGTH, max_length=_TRIPLE_LENGTH),
    AfterValidator(_finite),
]


class Param(_Strict):
    """One declared parameter: its type, one of the key library's, and its value."""

    type: Literal[PARAM_TYPES]  # type: ignore[valid-type]
    value: bool | int | float | str


Params = Annotated[dict[str, Param], Field(max_length=MOST_PARAMS)]
PlacedParams = Annotated[dict[str, bool | int | float | str], Field(max_length=MOST_PARAMS)]
MemberPath = Annotated[list[str], Field(min_length=1, max_length=MOST_PATH_DEPTH)]


def _typed(values: Mapping[str, object], types: Mapping[str, str], what: str) -> None:
    try:
        typed_params(values, types)
    except ItemKeyError as exc:
        raise ValueError(f"{what} do not fit their declared types: {exc}") from exc


class ItemRef(_Strict):
    """Another item, by its id, the params it is placed with, and its key."""

    id: str
    params: PlacedParams = Field(default_factory=dict)
    key: Key


class Placement(_Strict):
    """A member: an item placed once by a pose, or once for each pose of a pattern.

    ``at`` and ``pattern`` are not both given; neither places it where its parent's
    origin is. ``release`` is the heading it comes off along; ``use`` whether a step
    puts it on whole (``unit``) or its parent's steps open it (``opened``).
    """

    name: str
    display_name: str | None = None
    ref: ItemRef
    at: Pose | None = None
    pattern: Annotated[list[Pose], Field(min_length=1, max_length=MOST_PATTERN_COPIES)] | None = (
        None
    )
    release: Triple | None = None
    use: Literal["unit", "opened"] = "unit"

    @field_validator("name")
    @classmethod
    def _path_safe(cls, name: str) -> str:
        return _member_name(name)

    @field_validator("display_name")
    @classmethod
    def _shows_something(cls, display: str | None) -> str | None:
        if display is not None and (len(display) > NAME_MAX or not readable(display)):
            raise ValueError(f"display name {display!r} shows nothing or is not one a name may be")
        return display

    @model_validator(mode="after")
    def _one_way_to_place(self) -> Placement:
        if self.at is not None and self.pattern is not None:
            raise ValueError(f"member {self.name!r} gives both a pose and a pattern; give one")
        return self

    def copy_names(self) -> list[str]:
        """The name of each copy a pattern places, in the pattern's order; none without one."""
        return [copy_name(self.name, index) for index in range(len(self.pattern or ()))]


class Feature(_Strict):
    """A named frame an item can be mated by."""

    name: str
    kind: Literal["bore", "peg", "face", "slot", "free"]
    frame: Pose
    sizes: Annotated[dict[str, float], Field(max_length=MOST_SIZES)] = Field(default_factory=dict)

    @field_validator("sizes")
    @classmethod
    def _finite_sizes(cls, sizes: dict[str, float]) -> dict[str, float]:
        _finite(list(sizes.values()))
        return sizes


class FeatureRef(_Strict):
    """A feature of a member: the member path down to the item holding it, and the
    feature's name there. An offer is one, offered as the item's own; so is each
    end of a joint."""

    path: MemberPath
    feature: str


class Joint(_Strict):
    """Two features held together, and the fit they are held by, if one is named."""

    ends: Annotated[list[FeatureRef], Field(min_length=2, max_length=2)]
    fit: str | None = None


class Interface(_Strict):
    """What an item shows its parent: its box, its origin, its features and its offers."""

    envelope: Triple | None = None
    origin: Pose | None = None
    features: Annotated[list[Feature], Field(max_length=MOST_FEATURES)] = Field(
        default_factory=list
    )
    offers: Annotated[list[FeatureRef], Field(max_length=MOST_OFFERS)] = Field(default_factory=list)

    @field_validator("features")
    @classmethod
    def _named_once(cls, features: list[Feature]) -> list[Feature]:
        _unique((feature.name for feature in features), "feature names")
        return features


class Step(_Strict):
    """One instruction: the members it puts on, and where it holds any of them."""

    instruction: str
    members: Annotated[list[str], Field(max_length=MOST_STEP_NAMES)] = Field(default_factory=list)
    pose: Annotated[dict[str, Pose], Field(max_length=MOST_STEP_NAMES)] = Field(
        default_factory=dict
    )


class SolidBody(_Strict):
    """One solid, built by ``recipe``: the recipe's source, with one ``params`` literal."""

    kind: Literal["solid"]
    recipe: str


class MembersBody(_Strict):
    """Other items placed. Geometry is only ever at the leaves.

    ``motion`` is reserved: no motion is read for a schema-2 item yet, so one that
    states any is refused rather than carried unread.
    """

    kind: Literal["members"]
    members: Annotated[list[Placement], Field(max_length=MOST_MEMBERS)]
    joints: Annotated[list[Joint], Field(max_length=MOST_JOINTS)] = Field(default_factory=list)
    steps: Annotated[list[Step], Field(max_length=MOST_STEPS)] = Field(default_factory=list)
    motion: None = None

    @model_validator(mode="after")
    def _names_resolve(self) -> MembersBody:
        _unique((placed.name for placed in self.members), "member names within a body")
        known = self.addresses()
        for step in self.steps:
            for name in [*step.members, *step.pose]:
                if name not in known:
                    raise ValueError(f"a step names {name!r}, which is no member of this body")
        for joint in self.joints:
            for end in joint.ends:
                _resolves(end.path, known, "a joint")
        return self

    def addresses(self) -> set[str]:
        """Every name a member or a copy of one is addressed by in this body."""
        found = set()
        for placed in self.members:
            found.add(placed.name)
            found.update(placed.copy_names())
        return found


def _resolves(path: list[str], known: set[str], what: str) -> None:
    """Refuse ``path`` unless its head is one of ``known`` and each segment is a name."""
    head, *rest = path
    if head not in known:
        raise ValueError(f"{what} goes through {head!r}, which is no member of this body")
    for segment in rest:
        if not _addressable(segment):
            raise ValueError(f"{what} goes through {segment!r}, which is no member name")


def _addressable(segment: str) -> bool:
    """Whether ``segment`` is a member name or a copy's name."""
    name, bracket, index = segment.partition("[")
    if bracket and not (index.endswith("]") and index[:-1].isdigit()):
        return False
    try:
        _member_name(name)
    except ValueError:
        return False
    return True


class ItemV2(_Strict):
    """A schema-2 item. ``key`` is the item key of the rest of the document."""

    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=True)

    schema_: Literal[2] = Field(alias="schema")
    id: str
    name: str
    domain: str
    units: str
    params: Params = Field(default_factory=dict)
    interface: Interface = Field(default_factory=Interface)
    body: Annotated[SolidBody | MembersBody, Field(discriminator="kind")]
    key: Key

    @field_validator("id")
    @classmethod
    def _has_an_id(cls, item_id: str) -> str:
        if not item_id.strip():
            raise ValueError("an item has an id")
        return item_id

    @field_validator("units")
    @classmethod
    def _in_millimetres(cls, units: str) -> str:
        if units != UNITS:
            raise ValueError(
                f"the item states its units as {units!r}; a schema-2 item is keyed in "
                f"millimetres, so an item in any other unit is refused, and nothing here "
                f"converts one: write it in {UNITS!r}"
            )
        return units

    @field_validator("domain")
    @classmethod
    def _registered(cls, domain: str) -> str:
        if find_domain(domain) is None:
            raise ValueError(f"unregistered catalog domain {domain!r}")
        return domain

    @model_validator(mode="after")
    def _params_and_offers(self) -> ItemV2:
        types = self.declared_types()
        _typed({n: p.value for n, p in self.params.items()}, types, "the declared params")
        if isinstance(self.body, SolidBody):
            _recipe_agrees(self.body.recipe, types)
            if self.interface.offers:
                raise ValueError("an item whose body is a solid has no members to offer from")
        else:
            known = self.body.addresses()
            for offer in self.interface.offers:
                _resolves(offer.path, known, "an offer")
        return self

    def declared_types(self) -> dict[str, str]:
        """Each declared parameter's type, by name."""
        return {name: param.type for name, param in self.params.items()}

    def member_keys(self) -> list[str]:
        """The key of every item this one places, each once, in the order first placed."""
        if isinstance(self.body, SolidBody):
            return []
        return list(dict.fromkeys(placed.ref.key for placed in self.body.members))


def _recipe_agrees(recipe: str, types: Mapping[str, str]) -> None:
    """Refuse a recipe the key library will not key, or whose ``params`` literal is
    not what is declared: other names, or a value that does not fit its type.

    The literal is held to the declaration as well as the declared values are,
    because a recipe run without a value for a name runs with the literal's.
    """
    try:
        canonical_recipe(recipe)
    except ItemKeyError as exc:
        raise ValueError(f"the recipe is not one an item can be keyed by: {exc}") from exc
    literal = extract_params(recipe)
    undeclared = sorted(set(literal) - set(types))
    absent = sorted(set(types) - set(literal))
    if undeclared or absent:
        raise ValueError(
            "the declared params must be the names in the recipe's params literal: "
            f"undeclared {undeclared}, not in the literal {absent}"
        )
    _typed(literal, types, "the recipe's params literal values")


def item_from_document(document: Any) -> ItemV2:
    """``document`` read as a schema-2 item, once its key is its own.

    Raises ``ValueError`` for anything :class:`ItemV2` refuses, and for a ``key``
    that is not the item key of the rest of the document.
    """
    if not isinstance(document, Mapping):
        raise ValueError("an item document is a JSON object")
    item = ItemV2.model_validate(document)
    try:
        computed = item_key(document)
    except ItemKeyError as exc:
        raise ValueError(f"item {item.id!r} cannot be keyed: {exc}") from exc
    if computed != item.key:
        raise ValueError(
            f"item {item.id!r} states the key {item.key}, but its document keys as {computed}"
        )
    return item
