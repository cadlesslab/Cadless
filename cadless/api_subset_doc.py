"""The words that describe the script policy to a model: the prompt's account of
the allowed build123d surface, and the examples beside it.

Apart from ``cadless.api_subset`` on purpose. A leaf is keyed on that file's
whole bytes, since the gate and the runtime read it; nothing here is read by
either, so this file is not among ``cadless.item_key.RUN_AND_BAKE_FILES`` and a
change of wording moves no key. What must agree with the policy is built from
it -- the builtins and the fonts named -- so the two cannot drift.
"""

from __future__ import annotations

from cadless.api_subset import SCRIPT_BUILTINS
from cadless.item_key import SHIPPED_FONTS

# What ``result`` may be, as the system prompt states it and as the edit and
# repair rounds of a turn that did not ask for an assembly close on it: one
# place, so they cannot ask for different things.
RESULT_SHAPE = (
    "one solid, or a `Compound(children=[...])` of the separate parts, each placed "
    "where it sits assembled and given a label"
)

# The builtins named to the model, from the allow-list itself so the two cannot
# drift: functions and types first, then the constants and exceptions.
_BUILTINS_LISTED = ", ".join(
    sorted(SCRIPT_BUILTINS, key=lambda name: (name[0].isupper(), name.lower()))
)

# The fonts a recipe may draw text in, named as the model is to name them.
_FONTS_LISTED = " or ".join(f'"{family}"' for family in SHIPPED_FONTS)
_FIRST_FONT = next(iter(SHIPPED_FONTS))

# Curated description of the allowed build123d surface, injected into the system
# prompt so the model targets exactly what the validator permits.
API_SUBSET_DOC = f"""\
Allowed building blocks (build123d, imported via `from build123d import *`):

Primitives (Algebra mode):  Box, Cylinder, Sphere, Cone, Torus, Wedge
2D + extrude:               Rectangle, Circle, RegularPolygon, Polygon, Text,
                            extrude(), revolve(), loft(), sweep()
Booleans:                   + (fuse), - (cut), & (intersect)
Modifiers:                  fillet(), chamfer(), mirror(), offset(), scale()
Placement:                  Pos(x, y, z), Rot(x, y, z), Plane, Location, and the
                            `*` operator to place objects (e.g. Pos(0,0,5) * Box(...))
Selectors:                  .edges(), .faces(), .vertices(), .wires(), and group
                            selectors like .edges().group_by(Axis.Z)[-1]
Helpers:                    Axis, Align, Mode, Vector, math module

Rules the generated code MUST follow:
  * Only `from build123d import *`, `import math`, and `import copy` are allowed
    -- never a submodule of build123d.
  * Assign the model (a Part/Solid/Compound) to a variable named `result`.
  * No file, network, OS, or process access of any kind: build123d's import_*,
    export_* and font functions are not available.
  * No class definitions and no `match` statements; write functions instead.
  * No `__dunder__` names, and no attribute that starts with `_`.
  * The only attributes a script sets are `.label`, `.color`, `.location`,
    `.position`, `.orientation`, `.parent` and `.children`, on objects it made.
  * Build text with f-strings: `.format()` is not available.
  * Text draws only in a font the engine ships -- {_FONTS_LISTED} -- named as a
    literal: Text("A1", 8, font="{_FIRST_FONT}"). No font_path or font_style, and
    only characters that font draws.
  * The only builtins are {_BUILTINS_LISTED}; there is no type(), getattr() or
    hasattr().
  * Use millimetres as the unit.

Assemblies: a model of several parts is a Compound of separate solids.
  * Build each part on its own, in its own frame, then place it where it sits in
    the finished product with Pos(...) * Rot(...) * part.
  * Give every part a name: part.label = "wheel_fl". Give a sub-assembly its own
    Compound(children=[...], label="front_axle"); nesting is allowed.
  * A part that rests on or is fastened to another meets it face to face, at the
    sizes asked: a table top sits on its legs, with no gap between them. Faces
    that only touch are fine; no two parts share any volume (the engine measures
    both).
  * Leave clearance only at a joint that moves or is printed in place -- a
    hinge, a slide, a link of a chain -- and take it out of the hole or socket,
    never out of a size the request gave. Never fuse two parts that must move or
    be printed apart: a part printed in place is still its own part.
  * result = Compound(children=[...]) of the parts. A one-part model is just that
    part.
"""

# A minimal example that PASSES the policy.
ALLOWED_EXAMPLE = """\
from build123d import *

length, width, height = 40, 20, 10
result = Box(length, width, height)
result = fillet(result.edges().filter_by(Axis.Z), radius=2)
"""

# An example that is REJECTED (banned import + file write).
REJECTED_EXAMPLE = """\
import os
from build123d import *

result = Box(10, 10, 10)
os.system("rm -rf /")
open("/tmp/leak", "w").write("nope")
"""
