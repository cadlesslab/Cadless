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

from cadless import _held
from cadless._worker_child import LEAF_MEMORY, LEAF_SOLID, RUN_BYTES, RUNTIME, runtime_here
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

#: How a held leaf's child starts, before its own module is loaded: the
#: interpreter and the little this runs load first, so for the moment that
#: takes another process of its user can still open what it holds -- read its
#: sealed recipe, write on its output -- though not change its recipe, its
#: solid or the result it reports. It first asks the OOM killer to end it before
#: a process that asks less, which helps where a leaf is not hostile: one can
#: ask otherwise again, so it is no guarantee. It has to be asked first: once
#: undumpable, the process cannot ask it.
UNREACHABLE = (
    "import ctypes\n"
    "with open('/proc/self/oom_score_adj', 'w') as fh:\n    fh.write('1000')\n"
    "ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n"
)
LEAF_START = (
    UNREACHABLE
    + f"import runpy\nrunpy.run_module({CHILD_MODULE!r}, run_name='__main__', alter_sys=True)\n"
)


def child_environment(
    run_bytes: int | None = None, *, leaf_memory: int | None = None
) -> dict[str, str]:
    """The environment a build's child runs in: this process's, less the settings
    that could change what a script does, with the string hash seed fixed at 0 and
    UTF-8 mode on, so the child reads the script and writes its report in UTF-8,
    as this process writes and reads them, whatever the locale. ``run_bytes`` is
    the most the child's files may hold in all, and ``leaf_memory`` the data a
    closure's leaf may hold past its kernel, each named to it here rather than in
    an argument, whose places the child's modes read by position. What a holder
    and a leaf's channel name is left out, for them to name."""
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
    for named in (RUN_BYTES, LEAF_MEMORY, LEAF_SOLID, _held.LIMITS, _held.PASSED, _held.REPORT):
        env.pop(named, None)
    if run_bytes is not None:
        env[RUN_BYTES] = str(run_bytes)
    if leaf_memory is not None:
        env[LEAF_MEMORY] = str(leaf_memory)
    # The files a leaf key can hold, as this process reads them: the child
    # refuses to run unless its own are the same, so a child that imports a copy
    # of the engine (from its working directory, or another path) differing in
    # any of them builds nothing. A copy differing only elsewhere still runs.
    env[RUNTIME] = runtime_here()
    return env


def child_command(args: list[str], *, held_leaf: bool = False) -> list[str]:
    """The command that runs a build's child with ``args``: this interpreter, with
    no option of its own, running :data:`CHILD_MODULE`; for a leaf whose holder
    hands it a channel (``held_leaf``), through :data:`LEAF_START`."""
    start = ["-c", LEAF_START] if held_leaf else ["-m", CHILD_MODULE]
    return [sys.executable, *start, *args]


class LeafRefused(ValueError):
    """A leaf's recipe and params make no script a leaf's build runs; why, in a sentence."""


def leaf_script(recipe: str, params: Mapping[str, object]) -> str:
    """The script a leaf's build runs: ``recipe`` with ``params`` written into its
    literal, exactly there and nowhere else, once the closed-recipe rules pass it
    as the child will run it (a param is text the recipe writes too), and only
    where it has a UTF-8 form, the encoding the child reads it in.

    Made whole here, so the script a leaf's key names never passes through the
    code that is not keyed, whether it is written to a file or handed over on a
    leaf's channel. Raises :class:`LeafRefused` where the params cannot be
    written in, the rules refuse what they make, or it is not UTF-8 text.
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
        code.encode("utf-8")
    except UnicodeEncodeError as refused:
        raise LeafRefused(f"the script is not UTF-8 text: {refused}") from None
    return code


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
