"""A kit of many recipes that each repeat the same helper functions.

The shape of a kit cut from one design by a packer: every recipe opens with the
same imports, constants and helpers, and closes with a few lines of its own.
"""

from __future__ import annotations

from tests.item_fixtures import assembly, leaf, member

#: What every recipe of the kit opens with: imports, two constants and nine
#: helpers, some reading the constants, the imports and one another.
HELPERS = '''\
from build123d import *
import math

WALL = 1.2
CLEARANCE = 0.15


def spaced(count, pitch):
    """Where ``count`` things stand in a row ``pitch`` apart, about the middle."""
    return [(index - (count - 1) / 2) * pitch for index in range(count)]


def around(count, radius, start=0.0):
    """Where ``count`` things stand on a circle, as (x, y) pairs."""
    found = []
    for index in range(count):
        angle = math.radians(start) + 2 * math.pi * index / count
        found.append((radius * math.cos(angle), radius * math.sin(angle)))
    return found


def tube(outer, inner, height):
    """A tube standing on the plane, its bore opened by the clearance."""
    bore = min(inner + CLEARANCE, outer - WALL / 4)
    return Pos(0, 0, height / 2) * (Cylinder(outer, height) - Cylinder(bore, height))


def slab(width, depth, thick):
    """A slab standing on the plane."""
    return Pos(0, 0, thick / 2) * Box(width, depth, thick)


def drilled(body, places, radius, depth):
    """``body`` with a hole of ``radius`` at each of ``places``, from the plane up."""
    for x, y in places:
        body = body - Pos(x, y, depth / 2) * Cylinder(radius + CLEARANCE / 2, depth)
    return body


def ribbed(body, width, depth, thick, count):
    """``body`` with ``count`` ribs across it, each a wall thick."""
    for at in spaced(count, depth / (count + 1)):
        body = body + Pos(0, at, thick + WALL / 2) * Box(width, WALL, WALL)
    return body


def flanged(outer, inner, height, flange, holes):
    """A tube on a round flange, the flange drilled on a circle."""
    base = Pos(0, 0, WALL / 2) * Cylinder(flange, WALL)
    base = drilled(base, around(holes, (outer + flange) / 2), WALL, WALL)
    return base + Pos(0, 0, WALL) * tube(outer, inner, height)


def stepped(width, depth, thick, steps):
    """A slab that steps in by a wall, ``steps`` times, each step a slab thick."""
    body = slab(width, depth, thick)
    for step in range(1, steps + 1):
        inset = 2 * WALL * step
        if width - inset <= WALL or depth - inset <= WALL:
            break
        body = body + Pos(0, 0, thick * step) * slab(width - inset, depth - inset, thick)
    return body


def lugged(body, width, thick, radius):
    """``body`` with a drilled lug at each end of its width."""
    for side in (-1, 1):
        lug = Pos(side * width / 2, 0, thick / 2) * Cylinder(radius, thick)
        hole = Pos(side * width / 2, 0, thick / 2) * Cylinder(radius / 2, thick)
        body = body + lug - hole
    return body

'''

#: The few lines of its own a recipe closes with, by shape of code; ``{n}`` is
#: what tells two recipes of one shape apart.
_OWN = (
    "params = {{'w': 20.0, 'd': 12.0}}\n\n"
    "result = ribbed(slab(params['w'] + {n}, params['d'], WALL * 2), params['w'], params['d'], "
    "WALL * 2, 2)\n",
    "params = {{'r': 6.0, 'h': 10.0}}\n\n"
    "result = flanged(params['r'] + {n} / 10, params['r'] / 2, params['h'], params['r'] * 2, 4)\n",
    "params = {{'w': 24.0, 'd': 16.0}}\n\n"
    "result = lugged(stepped(params['w'], params['d'] + {n}, WALL * 2, 2), params['w'], "
    "WALL * 2, 3.0)\n",
    "params = {{'w': 18.0, 'n': 3}}\n\n"
    "plate = slab(params['w'] + {n}, 10.0, WALL * 3)\n"
    "result = drilled(plate, [(x, 0) for x in spaced(params['n'], 5.0)], 1.0, WALL * 3)\n",
    "params = {{'r': 5.0, 'h': 14.0}}\n\n"
    "result = tube(params['r'] + {n} / 10, params['r'] - WALL, params['h'])\n",
)

_DECLARED = (
    {"w": ("float", 20.0), "d": ("float", 12.0)},
    {"r": ("float", 6.0), "h": ("float", 10.0)},
    {"w": ("float", 24.0), "d": ("float", 16.0)},
    {"w": ("float", 18.0), "n": ("int", 3)},
    {"r": ("float", 5.0), "h": ("float", 14.0)},
)


def kit_recipe(number: int) -> str:
    """The recipe of the kit's piece ``number``: the helpers, then a few lines of its own."""
    return HELPERS + "\n" + _OWN[number % len(_OWN)].format(n=number)


def kit_documents(pieces: int, group: int = 12) -> list[dict]:
    """A kit of ``pieces`` distinct recipes as item documents, the root first: each
    piece a leaf, ``group`` of them to a sub-assembly, the sub-assemblies in a row."""
    leaves = []
    for number in range(pieces):
        declared = _DECLARED[number % len(_DECLARED)]
        params = {name: {"type": kind, "value": value} for name, (kind, value) in declared.items()}
        leaves.append(leaf(f"piece-{number}", recipe=kit_recipe(number), params=params))
    groups = []
    for start in range(0, pieces, group):
        held = leaves[start : start + group]
        members = [
            member(f"p{start + n}", piece, at=[40.0 * n, 0, 0, 0, 0, 0, 1])
            for n, piece in enumerate(held)
        ]
        groups.append(assembly(f"group-{start // group}", members))
    root = assembly(
        "kit",
        [member(f"g{n}", held, at=[0, 60.0 * n, 0, 0, 0, 0, 1]) for n, held in enumerate(groups)],
    )
    return [root, *groups, *leaves]


# --- kits of the size of a real one ---------------------------------------------------


def pool_helper(number: int) -> str:
    """Helper ``number`` of a kit's pool: one of the functions several recipes of a
    kit cut from one design open with, each its own text."""
    return (
        f"def part_{number:03d}(width, depth, thick, count={number % 5 + 2}):\n"
        f'    """A slab drilled along its width, the way piece family {number} is."""\n'
        "    body = Pos(0, 0, thick / 2) * Box(width, depth, thick)\n"
        f'    body.label = f"slab-{number}-{{count}}x{{width:.0f}}"\n'
        f"    pitch = width / (count + {number % 3 + 1})\n"
        "    for index in range(count):\n"
        "        at = (index - (count - 1) / 2) * pitch\n"
        f"        hole = Cylinder(min(depth, thick) / {number % 7 + 4}, thick)\n"
        "        body = body - Pos(at, 0, thick / 2) * hole\n"
        f"    return body + Pos(0, 0, thick + {number + 1} / 100) * Box(width / 2, depth / 2, 0.4)\n"
    )


def shaped_recipe(number: int, pool: int, each: int, own: int, notes: int = 0) -> str:
    """Recipe ``number`` of a kit whose recipes draw ``each`` helpers from a pool of
    ``pool`` and close with ``own`` statements of their own, under ``notes`` lines
    of comment. Each helper and each recipe names what it builds with an
    f-string, as a kit's recipes do: a formatted field costs a parse more than
    its bytes."""
    helpers = sorted({(number * each + slot) % pool for slot in range(each)})
    lines = [f"# Piece {number}: cut from the kit's one design, line {n}." for n in range(notes)]
    lines += ["from build123d import *", "", "params = {'w': 20.0, 'd': 12.0}", ""]
    lines += [pool_helper(helper) for helper in helpers]
    lines.append(f"body = part_{helpers[0]:03d}(params['w'] + {number}, params['d'], 2.0)")
    for line in range(own):
        helper = helpers[line % len(helpers)]
        lines.append(
            f"body = body + Pos({line + 1} * params['w'], {number}.0, 0) * "
            f"part_{helper:03d}(params['w'] / {line + 2}, params['d'] + {number}, 1.{line})"
        )
    lines.append(f"body.label = f\"piece-{number}-{{params['w']:.0f}}x{{params['d']:.0f}}\"")
    lines.append("result = body")
    return "\n".join(lines) + "\n"


def shaped_kit(
    pieces: int,
    *,
    pool: int,
    each: int,
    own: int,
    notes: int = 0,
    group: int = 14,
    again: int = 0,
) -> list[dict]:
    """A kit of ``pieces`` distinct recipes (:func:`shaped_recipe`) as item
    documents, the root first: ``group`` leaves to a sub-assembly, the first
    ``again`` leaves placed a second time in theirs."""
    params = {"w": {"type": "float", "value": 20.0}, "d": {"type": "float", "value": 12.0}}
    leaves = [
        leaf(f"piece-{n}", recipe=shaped_recipe(n, pool, each, own, notes), params=params)
        for n in range(pieces)
    ]
    groups = []
    for start in range(0, pieces, group):
        members = []
        for n, piece in enumerate(leaves[start : start + group], start=start):
            members.append(member(f"p{n}", piece, at=[400.0 * (n - start), 0, 0, 0, 0, 0, 1]))
            if n < again:
                members.append(member(f"q{n}", piece, at=[400.0 * (n - start), 90, 0, 0, 0, 0, 1]))
        groups.append(assembly(f"group-{start // group}", members))
    root = assembly(
        "kit",
        [member(f"g{n}", held, at=[0, 600.0 * n, 0, 0, 0, 0, 1]) for n, held in enumerate(groups)],
    )
    return [root, *groups, *leaves]


#: The two pilot kits a 256 KiB script and 1 MiB of package code refused, by
#: shape: distinct recipes, the functions they share, and how much each holds.
SMALLER_PILOT_SHAPE = {"pieces": 151, "pool": 88, "each": 7, "own": 12, "notes": 8, "group": 14}
LARGER_PILOT_SHAPE = {
    "pieces": 291,
    "pool": 134,
    "each": 5,
    "own": 14,
    "notes": 12,
    "group": 13,
    "again": 226,
}
