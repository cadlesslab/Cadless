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
from cadless._worker_child import (
    CHILD_MODULE,
    LEAF_MEMORY,
    LEAF_SOLID,
    LEAF_START,
    RUN_BYTES,
    RUNTIME,
    SEALED,
    runtime_here,
)
from cadless.params import apply_param_overrides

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


#: What a holder and a leaf's channel may add to :func:`child_environment`'s
#: environment: the limits the holder sets, the descriptors it passes on and
#: reports on, and the socket a leaf sends its solid on. Nothing else.
TRANSPORT = frozenset({_held.LIMITS, _held.PASSED, _held.REPORT, LEAF_SOLID})


def with_transport(env: Mapping[str, str], transport: Mapping[str, str]) -> dict[str, str]:
    """``env``, as :func:`child_environment` made it, with ``transport`` added.

    Raises ``ValueError`` for a name outside :data:`TRANSPORT`, or one ``env``
    holds already, so nothing outside this file sets what a child builds under.
    """
    unknown = sorted(set(transport) - TRANSPORT) or sorted(set(transport) & set(env))
    if unknown:
        raise ValueError(f"not a transport setting a child may be handed: {', '.join(unknown)}")
    return {**env, **transport}


def sealed_script(code: str) -> int:
    """``code`` as UTF-8 in a memory file no process can change, sealed before any
    child is started; its descriptor, which the caller closes. The script a held
    leaf's key names, handed over by nothing another process can name.

    Raises ``OSError`` where the file cannot be made or sealed.
    """
    import fcntl  # noqa: PLC0415 - POSIX, and only where a holder runs the child

    fd = os.memfd_create("leaf-recipe", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        view = memoryview(code.encode("utf-8"))
        while view:
            view = view[os.write(fd, view) :]
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, SEALED | fcntl.F_SEAL_SEAL)
    except BaseException:
        os.close(fd)
        raise
    return fd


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
