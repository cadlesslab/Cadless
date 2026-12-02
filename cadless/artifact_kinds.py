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

#: The solid a build of one part leaves for the solid store. Not an artifact
#: kind: no version registers it, so nothing a reader is shown changes for it.
SOLID_FILE = "solid.brep"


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
