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

_LEAF_PREFIX, _LEAF_SUFFIX = "leaf_", ".brep"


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
    number = name.removeprefix(_LEAF_PREFIX).removesuffix(_LEAF_SUFFIX)
    if len(number) + len(_LEAF_PREFIX) + len(_LEAF_SUFFIX) != len(name):
        return None
    if not (number.isascii() and number.isdigit()) or number != str(int(number)):
        return None
    return int(number)


def earlier_leaf(name: str) -> bool:
    """Whether ``name`` is a leaf's however its number is spelled, as an earlier run's is cleared."""
    return name.startswith(_LEAF_PREFIX) and name.endswith(_LEAF_SUFFIX)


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
