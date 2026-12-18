"""How a build's child is started, and the script it is handed.

The parent (:mod:`cadless.worker`) never runs a recipe, but what it hands the
child decides the solid as surely as the child's own code: the script written
out for it (for a leaf, the recipe with its params written into its literal),
the environment, the interpreter and module the child runs as, and, for a
leaf, the arguments that say how its solid is left for the store. Those are
here, so that this file is hashed into every leaf key
(:data:`cadless.item_key.RUN_AND_BAKE_FILES`) and the rest of the parent -- its
clocks, caps, messages, staging and transport -- is not.

The child does not take its interpreter settings or its own files on trust:
it refuses to run under any other settings than the ones
:func:`child_environment` sets (:func:`cadless._worker_child.interpreter_unsettled`),
or from a copy of the engine whose keyed or helper files differ from the ones
this process keys with, so a parent that overrode either would fail its builds
rather than build another solid under the same key. What the parent does with the solid once the child has left it --
reading it, sending it on, filing it under a leaf's number -- is outside the
key: a fault there is a fault in what was stored, and is put right by retiring
what it stored.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

from cadless._worker_child import RUN_BYTES, RUNTIME, runtime_here
from cadless.params import apply_param_overrides

#: The module a build's child runs as.
CHILD_MODULE = "cadless._worker_child"

#: The name the script is written under, in a directory of its own.
SCRIPT = "model.py"

# The interpreter settings a build's child keeps from this process's environment:
# where Python, its packages and its bytecode live. Any other PYTHON* variable is
# dropped, since several can change what a script does (the hash seed orders a set
# of strings, the optimisation level strips an assert, the digit limit decides
# whether str() of a large integer raises, the warning filters whether a syntax
# warning is an error).
KEPT_PYTHON_SETTINGS = frozenset(
    {
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONNOUSERSITE",
        "PYTHONPYCACHEPREFIX",
        "PYTHONSAFEPATH",
    }
)

#: The one kind a leaf's child is asked for: it has to be asked for some, and
#: its file, never read, costs no mesh. The store takes the solid the child
#: leaves beside it.
LEAF_KINDS = ("step",)

#: The scale a leaf is built at: none, so its solid is the one its recipe made.
_LEAF_SCALE = "1.0"


def child_environment(run_bytes: int | None = None) -> dict[str, str]:
    """The environment a build's child runs in: this process's, less the settings
    that could change what a script does, with the string hash seed fixed at 0 and
    UTF-8 mode on, so the child reads the script and writes its report in UTF-8,
    as this process writes and reads them, whatever the locale. ``run_bytes`` is
    the most the child's files may hold in all, named to it here rather than in
    an argument, whose places the child's modes read by position."""
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("PYTHON") or name in KEPT_PYTHON_SETTINGS
    }
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONUTF8"] = "1"
    # The size limit holds every file the child writes, and Python writes its
    # bytecode cache in one write it does not check, keeping a cut one as the
    # module for every later import of it. What the child imports is already
    # cached, or is compiled again.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop(RUN_BYTES, None)
    if run_bytes is not None:
        env[RUN_BYTES] = str(run_bytes)
    # The files a leaf key can hold, as this process reads them: the child
    # refuses to run unless its own are the same, so a child that imports a copy
    # of the engine (from its working directory, or another path) differing in
    # any of them builds nothing. A copy differing only elsewhere still runs.
    env[RUNTIME] = runtime_here()
    return env


def child_command(args: list[str]) -> list[str]:
    """The command that runs a build's child with ``args``: this interpreter, with
    no option of its own, running :data:`CHILD_MODULE`."""
    return [sys.executable, "-m", CHILD_MODULE, *args]


class LeafRefused(ValueError):
    """A leaf's recipe and params make no script a leaf's build runs; why, in a sentence."""


def prepare_leaf(directory: str, recipe: str, params: Mapping[str, object]) -> str:
    """Write the script a leaf's build runs into ``directory``, and return its path:
    ``recipe`` with ``params`` written into its literal, exactly there and nowhere
    else, once the closed-recipe rules pass it as the child will run it (a param
    is text the recipe writes too).

    Made whole here, so the script a leaf's key names never passes through the
    code that is not keyed. Raises :class:`LeafRefused` where the params cannot
    be written in, or the rules refuse what they make.
    """
    from cadless.validation import validate_recipe  # noqa: PLC0415 - only a closure needs it

    try:
        code = apply_param_overrides(recipe, dict(params))
    except (ValueError, SyntaxError) as refused:
        raise LeafRefused(f"its params cannot be written into it: {refused}") from None
    gated = validate_recipe(code)
    if not gated:
        raise LeafRefused(f"the recipe is refused: {'; '.join(gated.reasons)}")
    try:
        return write_script(directory, code)
    except UnicodeEncodeError as refused:
        raise LeafRefused(f"the script is not UTF-8 text: {refused}") from None


def write_script(directory: str, code: str) -> str:
    """Write ``code`` as UTF-8, the encoding the child reads it in, to :data:`SCRIPT`
    in ``directory``, and return its path.

    Raises ``UnicodeEncodeError`` where ``code`` has no UTF-8 form.
    """
    path = os.path.join(directory, SCRIPT)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(code)
    return path


def leaf_arguments(code_file: str, out: str) -> list[str]:
    """The child's first arguments for a leaf's build: its script, the directory it
    writes into, no scale and no measurement of how parts relate."""
    return [code_file, out, _LEAF_SCALE, ""]
