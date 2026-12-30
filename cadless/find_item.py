"""Finding a stored item by its interface: the box it fits in and the features it mates by.

A node's interface is the schema-2 one: an envelope, and named features each of a
kind with named sizes. A query asks for an envelope that fits a box, for features
of given kinds and sizes, and for a text. What may answer is the store's to
decide, since only the store knows whose versions hold which nodes; what counts
as an answer is decided here, by pure functions, so the rule has one place.

The text is matched as plain text, not by embedding. Embedding a query is a model
call on every provider that has one, and a search that cost money on each request
is not one a route may offer; ranking by the knowledge entries' vectors waits for
an embedding that runs locally.

Every input is parsed strictly. A query arrives from a request, so a number is
read by a fixed ASCII pattern rather than by ``float``, which would take ``nan``,
``inf``, ``1_0`` and other scripts' digits; and every length and count is bounded
before it is used.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, get_args

from cadless.catalog.aside import set_aside
from cadless.catalog.item import Feature, Interface

if TYPE_CHECKING:
    from cadless.scoped_store import AnyStore

logger = logging.getLogger(__name__)

#: The feature kinds a query may name: the schema-2 item's own.
FEATURE_KINDS: tuple[str, ...] = get_args(Feature.model_fields["kind"].annotation)

FITS_TEXT_MAX = 64
FEATURE_TEXT_MAX = 48
QUERY_TEXT_MAX = 100
MOST_FEATURE_TERMS = 4
#: The largest size, in millimetres, a query may give: a bound on input, not a printer's.
SIZE_MAX_MM = 10_000.0
#: Sizes are compared on a grid of hundredths of a millimetre, the finest a query
#: may write; two sizes in the same cell of that grid are the same size.
SIZE_GRID_PER_MM = 100
DEFAULT_RESULTS = 20
MOST_RESULTS = 50
#: Projects listed as sources for one result; a node many projects hold is named by a few.
MOST_SOURCES = 8
#: Distinct nodes one search examines at most. Each is parsed and matched, so this,
#: not the number of answers, is what bounds the work a request can ask for.
MOST_NODES_SCANNED = 2_000

_NUMBER = re.compile(r"[0-9]{1,5}(?:\.[0-9]{1,2})?")
_SIZE_NAME = re.compile(r"[A-Za-z0-9_-]{1,24}")
_NODE_KEY = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FeatureTerm:
    """A feature asked for: its kind, and the size it must have under ``name``, if given."""

    kind: str
    name: str | None = None
    size: float | None = None


@dataclass(frozen=True)
class InterfaceQuery:
    """What a found item's interface must meet. An empty query is met by every interface."""

    fits: tuple[float, float, float] | None = None
    features: tuple[FeatureTerm, ...] = ()


@dataclass(frozen=True)
class ItemSource:
    """A readable project holding a found node, by the newest of its versions that holds it."""

    project_id: int
    project_name: str
    catalog_item_id: str | None
    version_id: int


@dataclass(frozen=True)
class FoundItem:
    """A node meeting a query: its key and kind, its interface, and where the caller sees it."""

    key: str
    kind: str
    interface: dict
    sources: tuple[ItemSource, ...]


@dataclass(frozen=True)
class ItemsFound:
    """The answers to one search, whether it stopped with more left to look at, and
    the key to go on after when it did."""

    items: tuple[FoundItem, ...]
    more: bool
    after: str | None = None


def _size(text: str, what: str) -> float:
    if not _NUMBER.fullmatch(text):
        raise ValueError(f"{what} {text!r} is not a size in millimetres")
    value = float(text)
    if not 0.0 < value <= SIZE_MAX_MM:
        raise ValueError(f"{what} {text!r} is not above 0 and at most {SIZE_MAX_MM:g} mm")
    return value


def parse_fits(text: str) -> tuple[float, float, float]:
    """Read ``x,y,z`` as a box in millimetres. Raises ``ValueError`` for anything else."""
    if len(text) > FITS_TEXT_MAX:
        raise ValueError(f"an envelope is at most {FITS_TEXT_MAX} characters")
    parts = text.split(",")
    if len(parts) != 3:
        raise ValueError(f"an envelope is three sizes, x,y,z; {text!r} is not")
    x, y, z = (_size(part, "an envelope size") for part in parts)
    return (x, y, z)


def parse_feature(text: str) -> FeatureTerm:
    """Read ``kind`` or ``kind:name=size``. Raises ``ValueError`` for anything else.

    A size is asked for by its name: a bore's diameter and its depth are both
    sizes of it, and a 5.2 mm deep hole is not a 5.2 mm bore.
    """
    if len(text) > FEATURE_TEXT_MAX:
        raise ValueError(f"a feature is at most {FEATURE_TEXT_MAX} characters")
    kind, colon, sized = text.partition(":")
    if kind not in FEATURE_KINDS:
        raise ValueError(f"a feature's kind is one of {', '.join(FEATURE_KINDS)}; not {kind!r}")
    if not colon:
        return FeatureTerm(kind)
    name, equals, size = sized.partition("=")
    if not equals or not _SIZE_NAME.fullmatch(name):
        raise ValueError(f"a feature's size is written name=size, as diameter=5.2; not {sized!r}")
    return FeatureTerm(kind, name, _size(size, "a feature size"))


def interface_query(fits: str | None, features: Sequence[str]) -> InterfaceQuery:
    """Parse a request's ``fits`` and ``feature`` values. Raises ``ValueError`` on any."""
    if len(features) > MOST_FEATURE_TERMS:
        raise ValueError(f"at most {MOST_FEATURE_TERMS} features may be asked for")
    return InterfaceQuery(
        fits=parse_fits(fits) if fits is not None else None,
        features=tuple(parse_feature(feature) for feature in features),
    )


def check_text(text: str | None) -> str | None:
    """The text to match, folded, or ``None`` for none. Raises ``ValueError`` past the bound."""
    if text is None or not text.strip():
        return None
    if len(text) > QUERY_TEXT_MAX:
        raise ValueError(f"a search text is at most {QUERY_TEXT_MAX} characters")
    return text.strip().casefold()


def check_after(after: str | None) -> str | None:
    """``after`` where it is a node key, 64 lowercase hex digits. Raises ``ValueError`` otherwise."""
    if after is not None and not _NODE_KEY.fullmatch(after):
        raise ValueError("a search goes on after a node key: 64 lowercase hex digits")
    return after


def check_limit(limit: int) -> int:
    """``limit`` where it is from 1 to :data:`MOST_RESULTS`. Raises ``ValueError`` otherwise."""
    if not 1 <= limit <= MOST_RESULTS:
        raise ValueError(f"a search returns from 1 to {MOST_RESULTS} items")
    return limit


def meets(interface: Interface, query: InterfaceQuery) -> bool:
    """Whether ``interface`` meets ``query``.

    The envelope fits the box turned any way by quarter turns: its sizes and the
    box's are compared smallest to smallest. A part placed by an outline is posed
    by its placement, so a fit that needs it on its side is still a fit. An
    interface with no envelope meets no ``fits``.

    Each feature asked for is met by a feature of the item's own, a different one
    for each: two bores asked for are not met by one. A feature an item offers
    from a member counts as its own: the interface a catalog node records lists
    each offer resolved among its features, so it is read here as one of them.
    """
    if query.fits is not None:
        if interface.envelope is None:
            return False
        if any(
            size > box
            for size, box in zip(sorted(interface.envelope), sorted(query.fits), strict=True)
        ):
            return False
    return _each_met_by_its_own(interface.features, query.features)


def _cell(size: float) -> int:
    return round(size * SIZE_GRID_PER_MM)


def _meets_term(feature: Feature, term: FeatureTerm) -> bool:
    if feature.kind != term.kind:
        return False
    if term.name is None or term.size is None:
        return True
    size = feature.sizes.get(term.name)
    return size is not None and _cell(size) == _cell(term.size)


def _each_met_by_its_own(features: Sequence[Feature], terms: Sequence[FeatureTerm]) -> bool:
    """Whether each term is met by a distinct feature: a matching, found by augmenting paths."""
    candidates = [[i for i, f in enumerate(features) if _meets_term(f, t)] for t in terms]
    taken: dict[int, int] = {}  # feature index -> term index

    def place(term: int, seen: set[int]) -> bool:
        for feature in candidates[term]:
            if feature in seen:
                continue
            seen.add(feature)
            if feature not in taken or place(taken[feature], seen):
                taken[feature] = term
                return True
        return False

    return all(place(term, set()) for term in range(len(terms)))


def names(source: ItemSource, needle: str) -> bool:
    """Whether folded ``needle`` is in ``source``'s project name or catalog id."""
    if needle in source.project_name.casefold():
        return True
    # A copy set aside while its replacement loads answers to no id.
    if not source.catalog_item_id or set_aside(source.catalog_item_id) is not None:
        return False
    return needle in source.catalog_item_id.casefold()


def names_a_feature(interface: Interface, needle: str) -> bool:
    """Whether folded ``needle`` is in the name of one of ``interface``'s features."""
    return any(needle in feature.name.casefold() for feature in interface.features)


@dataclass(frozen=True)
class Candidate:
    """A readable node as the store found it: its recorded interface and its readable sources."""

    key: str
    kind: str
    interface_json: str
    sources: tuple[ItemSource, ...]


def answer(candidate: Candidate, query: InterfaceQuery, text: str | None) -> FoundItem | None:
    """``candidate`` as an answer to ``query`` and folded ``text``, or ``None`` where it is none.

    Its sources are listed newest first, those the text names before the rest, so
    the project a text search found it by is always among those listed. A
    recorded interface that does not read as one answers nothing rather than
    failing the whole search.
    """
    try:
        interface = Interface.model_validate_json(candidate.interface_json)
    except ValueError:
        logger.warning("the node %s keeps an interface that does not read", candidate.key)
        return None
    if not meets(interface, query):
        return None
    newest = sorted(candidate.sources, key=lambda source: source.version_id, reverse=True)
    named = [source for source in newest if text is not None and names(source, text)]
    if text is not None and not named and not names_a_feature(interface, text):
        return None
    listed = named + [source for source in newest if source not in named]
    return FoundItem(
        candidate.key, candidate.kind, interface.model_dump(), tuple(listed[:MOST_SOURCES])
    )


def answers(
    candidates: Sequence[Candidate], query: InterfaceQuery, text: str | None
) -> list[FoundItem]:
    """Each of ``candidates`` that answers, in order. Pure, so it can run off the event loop."""
    return [found for found in (answer(c, query, text) for c in candidates) if found is not None]


async def find_item(
    store: AnyStore,
    query: str | None,
    interface: InterfaceQuery,
    *,
    limit: int = DEFAULT_RESULTS,
    after: str | None = None,
) -> ItemsFound:
    """Reuse an item rather than write one: what the caller can read that meets the query.

    ``after`` goes on from where an earlier search with ``more`` stopped, as its
    ``after`` says. Raises ``ValueError`` for a text past its bound, a limit out
    of range or an ``after`` that is no node key.
    """
    return await store.find_items(
        interface=interface,
        text=check_text(query),
        limit=check_limit(limit),
        after=check_after(after),
    )
