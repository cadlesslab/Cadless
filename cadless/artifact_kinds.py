"""The artifact kinds a build writes, named apart from the code that writes them.

Kept free of any import so that reading them pulls in no engine configuration:
a catalog manifest's checks need these names, and reading a manifest must not
need an engine configured to run.
"""

#: The formats a part of a build can be exported to, one file per part each.
PART_KINDS = ("step", "glb", "stl", "obj")

#: The whole-assembly files, keyed by artifact kind. Not part kinds: each is one
#: file for the whole build, not one per part, so the per-part naming does not
#: describe it.
ASSEMBLY_FILES = {"assembly_glb": "assembly.glb", "assembly_step": "assembly.step"}

#: The solid a build leaves for the solid store. Not an artifact
#: kind: no version registers it, so nothing a reader is shown changes for it.
SOLID_FILE = "solid.brep"

#: A stored solid's coarser meshes, coarsest last, beside its ``model.glb``. Not
#: artifact kinds either: the store keeps them with the solid, no version does.
LEVEL_FILES = ("lod1.glb", "lod2.glb")

#: Where a build of several parts says how its parts place the solids it left
#: for the store, as a kit's parts say it. Not an artifact kind either.
KIT_FILE = "kit.json"

#: The files a build keeps of each distinct solid it places, at the solid's own
#: origin, keyed by artifact kind to the format each is written in. Not part
#: kinds: one file per solid rather than per part, numbered as the solids are,
#: and a part says which it places and where in its ``solid`` and ``location``.
SOLID_KINDS = {"solid_glb": "glb", "solid_step": "step"}

_LEAF_PREFIX, _LEAF_SUFFIX = "leaf_", ".brep"
_PART_SOLID_PREFIX = "solid_"


def leaf_file(n: int) -> str:
    """The name a closure's ``n``-th solid is written under once the worker has built it.

    Not an artifact either: the api stores the leaf and keeps no file of it.
    """
    return f"{_LEAF_PREFIX}{n}{_LEAF_SUFFIX}"


def leaf_number(name: str) -> int | None:
    """The ``n`` of a name :func:`leaf_file` writes, or ``None`` where ``name`` is none of them.

    Only as the writer spells it, plain ASCII digits with no leading zero:
    another spelling of the same number would name one solid twice.
    """
    return _number(name, _LEAF_PREFIX)


def earlier_leaf(name: str) -> bool:
    """Whether ``name`` is a leaf's however its number is spelled, as an earlier run's is cleared."""
    return name.startswith(_LEAF_PREFIX) and name.endswith(_LEAF_SUFFIX)


def part_solid_file(n: int) -> str:
    """The name a build of several parts leaves its ``n``-th distinct solid under, for the store.

    Not an artifact either: the api stores the solid and keeps no file of it.
    """
    return f"{_PART_SOLID_PREFIX}{n}{_LEAF_SUFFIX}"


def part_solid_number(name: str) -> int | None:
    """The ``n`` of a name :func:`part_solid_file` writes, or ``None``, as :func:`leaf_number` reads."""
    return _number(name, _PART_SOLID_PREFIX)


def earlier_part_solid(name: str) -> bool:
    """Whether ``name`` is a part solid's however its number is spelled, as :func:`earlier_leaf`."""
    return name.startswith(_PART_SOLID_PREFIX) and name.endswith(_LEAF_SUFFIX)


def solid_file(kind: str, n: int) -> str:
    """The name a build keeps its ``n``-th distinct solid under as a file of ``kind``,
    one of :data:`SOLID_KINDS`: ``solid_<n>.glb`` or ``solid_<n>.step``.

    Beside the solid it leaves for the store, ``solid_<n>.brep``, and numbered
    as it is, so the three files of one solid share their stem.
    """
    return f"{_PART_SOLID_PREFIX}{n}.{SOLID_KINDS[kind]}"


def solid_file_number(kind: str, name: str) -> int | None:
    """The ``n`` of a name :func:`solid_file` writes for ``kind``, or ``None``, as
    :func:`leaf_number` reads."""
    return _number(name, _PART_SOLID_PREFIX, "." + SOLID_KINDS[kind])


def earlier_solid_file(name: str) -> bool:
    """Whether ``name`` is a solid's file of a kind of :data:`SOLID_KINDS` however its
    number is spelled, as :func:`earlier_leaf` reads."""
    return name.startswith(_PART_SOLID_PREFIX) and any(
        name.endswith("." + suffix) for suffix in SOLID_KINDS.values()
    )


def placements(parts: list | None) -> list[tuple[int, list[float]]] | None:
    """Which solid each of ``parts`` places and where, or ``None`` where they do not say.

    The mark of a version kept in solids: every part carries the ``solid`` it
    places, by the number its files are kept under, and the ``location`` it
    places it at, twelve numbers in millimetres in the build's frame. A version
    built before solids were kept carries neither, and its readers keep to its
    world-frame part files; so does one whose list is missing or empty, or
    where any part lacks either, or places it by an integer too large for a
    float, since a part with no placement could only be drawn at a guess.
    """
    if not parts:
        return None
    found: list[tuple[int, list[float]]] = []
    for part in parts:
        solid = part.get("solid") if isinstance(part, dict) else None
        location = part.get("location") if isinstance(part, dict) else None
        if type(solid) is not int or not isinstance(location, list) or len(location) != 12:
            return None
        try:
            found.append((solid, [float(value) for value in location]))
        except OverflowError:  # an integer too large for a float places nothing
            return None
    return found


def _number(name: str, prefix: str, suffix: str = _LEAF_SUFFIX) -> int | None:
    # ``n`` of ``<prefix><n><suffix>``, spelled as the writer spells it: plain
    # ASCII digits with no leading zero, since another spelling of the same
    # number would name one solid twice.
    number = name.removeprefix(prefix).removesuffix(suffix)
    if len(number) + len(prefix) + len(suffix) != len(name):
        return None
    if not (number.isascii() and number.isdigit()) or number != str(int(number)):
        return None
    return int(number)


def parts_held(names: list | None, kinds: list[str]) -> int:
    """How many parts a version holds, given its build's part names and the kind
    of each file it has.

    Counted from everything that records a part -- the names, and the files of
    each part kind, which a build writes one per part -- because a part with no
    file of some kind cannot be seen from that kind's files alone.
    """
    counts: dict[str, int] = {}
    for kind in kinds:
        if kind in PART_KINDS:
            counts[kind] = counts.get(kind, 0) + 1
    return max([len(names or ()), *counts.values()])
