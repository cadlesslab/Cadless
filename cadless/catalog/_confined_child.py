"""The process a package's code is read in: see :mod:`cadless.catalog.confined`.

Run as ``python -m cadless.catalog._confined_child``. Reads one request from its
standard input, limits itself, does what the request asks, and writes one
answer, as JSON, to its standard output.

The request is the parent's own, pickled: it comes from the process that started
this one and from nowhere else. The answer is JSON, never a pickle: this process
has read a sender's code, and its parent takes from it only plain values.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import json
import os
import pickle
import resource
import sys
import time
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from cadless.catalog.domains import Domain, register_domain
from cadless.catalog.flatten import (
    FlattenRefused,
    flatten,
    flatten_closure,
    hand_runtime_names,
    runtime_names,
)
from cadless.catalog.importer import (
    OPENED_STEP,
    CatalogImportError,
    CatalogImportTooLarge,
    opening_parts,
    refuse_gated,
)
from cadless.catalog.pack import ITEM_RECIPE, ClsPackage, StepRefusal, verify_steps
from cadless.params import extract_params, unrecordable
from cadless.validation import validate_code, validate_recipe

#: How close to its limit the most this process ever held must have come for a
#: refusal to be read as one for want of memory. Each reader of code says its
#: own thing of code it ran out of memory on -- the gate, that it is too large
#: to check; the keying, that it is not a recipe -- and none says why, so a
#: refusal made at the limit is told as what it most likely is.
_NEAR = 32 * 1024 * 1024

_PAGE = resource.getpagesize()

#: The seconds between the processor time this process is stopped at and the
#: time it is killed at, should it not stop.
_GRACE = 5

#: The tasks that write a script, and so read the modelling library's names.
_FLATTENING = frozenset({"open", "flatten"})

#: A recipe gated before the limits are set, for what gating one loads.
_WARMING = "from build123d import Box\nparams = {'w': 1.0}\nresult = Box(params['w'], 1, 1)\n"


def answer(request: Mapping[str, Any]) -> dict[str, Any]:
    """What ``request`` comes to, as plain values, by its ``task``: the opening
    of a closure (``open``), the gate's verdict on a package's steps (``gate``)
    or on one script (``script``), or a closure of leaves written as one script
    (``flatten``); or the refusal it made, with its kind."""
    task = request["task"]
    if task == "names":
        return {"ok": True, "names": runtime_names()}
    most = request["parse"]
    try:
        if task == "script":
            _refuse_slow([("it", request["code"])], most)
            verdict = validate_code(request["code"])
            return {"ok": True, "passed": verdict.ok, "reasons": list(verdict.reasons)}
        if task == "flatten":
            if request["kind"] == "items":
                flat = flatten(request["items"], request["root"], seconds=request["seconds"])
            else:
                flat = flatten_closure(
                    request["items"], request["root"], request["parts"], seconds=request["seconds"]
                )
            _refuse_slow([("the script written", flat.code)], request["parse_script"])
            return {"ok": True, "code": flat.code, "params": flat.params}
        package = ClsPackage(
            entries=request["entries"],
            meta=request["meta"],
            canonical_digest=request["digest"],
            opening=request["opening"],
        )
        if task == "open":
            # First, and each read once: a recipe refused here is refused
            # before the rest are read, gated and flattened.
            _refuse_slow(
                (
                    (f"item {listed.id!r}'s recipe", _decoded(package, listed.entry(ITEM_RECIPE)))
                    for listed in package.closure()
                ),
                most,
            )
            entries, sizes, root, motion = opening_parts(package)
            script = entries[OPENED_STEP].decode("utf-8")
            _refuse_slow([("its script", script)], request["parse_script"])
            # What a check of the opening as a package asks of its one step
            # beside the gate, which the flatten has run over it: so the
            # parent may take the opening as gated.
            unrecorded = unrecordable(extract_params(script))
            if unrecorded is not None:
                refuse_gated([StepRefusal(path=OPENED_STEP, reasons=(unrecorded,))])
            return {
                "ok": True,
                "entries": {name: _text(blob) for name, blob in entries.items()},
                "sizes": sizes,
                "root": root,
                "motion": None if motion is None else _text(motion),
            }
        _refuse_slow(sorted(package.steps().items()), most)
        refused = verify_steps(package)
        return {"ok": True, "refused": [[item.path, list(item.reasons)] for item in refused]}
    except _Slow as slow:
        return {"ok": False, "kind": "slow", "detail": str(slow), "most": slow.most}
    except CatalogImportTooLarge as refused:
        return {"ok": False, "kind": "too_large", "detail": str(refused)}
    except CatalogImportError as refused:
        return {"ok": False, "kind": "error", "detail": str(refused)}
    except FlattenRefused as refused:
        return {"ok": False, "kind": "refused", "detail": str(refused)}


class _Slow(Exception):
    """Code that takes longer to parse once than a reading allows, named, with
    the seconds it was allowed."""

    def __init__(self, name: str, most: float) -> None:
        super().__init__(name)
        self.most = most


def _decoded(package: ClsPackage, name: str) -> str:
    """The entry ``name`` as text, or nothing where it is not there or not text:
    what is wrong with it is the reading's to say."""
    try:
        return package.entries.get(name, b"").decode("utf-8")
    except UnicodeDecodeError:
        return ""


def _refuse_slow(codes: Iterable[tuple[str, str]], most: float) -> None:
    """Raise for the first of ``codes``, each named, that takes more than ``most``
    seconds of this thread's processor time to parse once.

    Measured, not counted off the text: what makes a parse slow is the parser's
    own business, and differs between its versions. Code that does not parse is
    passed over, for the gate to refuse saying why.
    """
    for name, code in codes:
        started = time.thread_time()
        try:
            ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            # The parser says it is out of memory of code nested past its
            # stack, too: whether memory ran out is told from the limit.
            continue
        if time.thread_time() - started > most:
            raise _Slow(name, most)


def hand_domains(domains: Iterable[Domain]) -> None:
    """Register the catalog domains the parent has, in place of this process's
    own: a domain is registered by whatever extends the parent, in the parent,
    and an item filed under one is read here."""
    for domain in domains:
        register_domain(domain, replace=True)


def _text(blob: bytes) -> str:
    return base64.b64encode(blob).decode("ascii")


def _held() -> int | None:
    """The address space this process holds now, in bytes, or ``None`` where the
    system does not say."""
    try:
        return int(Path("/proc/self/statm").read_text().split()[0]) * _PAGE
    except (OSError, ValueError, IndexError):
        return None


def _peak() -> int | None:
    """The most address space this process ever held, in bytes, or ``None``."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmPeak:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _limit(memory: int, cpu: int) -> int | None:
    """Hold this process to ``memory`` bytes more than it holds now, and ``cpu``
    seconds of processor time more than it has used. Returns the address space
    it may reach, or ``None`` where it could not be limited in memory.

    Counted from here rather than from nothing: what the interpreter and the
    libraries the gate reads its names from map is the same for every package,
    and is not what a package's code costs.
    """
    used = resource.getrusage(resource.RUSAGE_SELF)
    spent = int(used.ru_utime + used.ru_stime) + 1
    with contextlib.suppress(ValueError, OSError):
        # The signal that says which limit it was comes at the first of the
        # two; at the second the process is killed with one that says nothing.
        resource.setrlimit(resource.RLIMIT_CPU, (spent + cpu, spent + cpu + _GRACE))
    held = _held()
    if held is None:
        return None
    most = held + memory
    try:
        resource.setrlimit(resource.RLIMIT_AS, (most, most))
    except (ValueError, OSError):
        return None
    return most


def may_read(most: int | None, unlimited: bool) -> bool:
    """Whether to read the code: where this process's memory is limited (``most``
    is the address space it may reach), or where the operator has said code may
    be read with no limit. Not otherwise: a parse of code made for it takes
    gigabytes, and the machine with it."""
    return most is not None or unlimited


def main() -> int:
    # A parse warns of each doubtful escape it meets, on standard error, and
    # code can hold one a line: megabytes of it for each megabyte read.
    warnings.simplefilter("ignore")
    # Before it is asked, and so before the limit: what the gate loads the
    # first time it runs is no part of what a package costs, and a child
    # started ahead of its reading has it done when the reading comes.
    validate_recipe(_WARMING)
    request = pickle.loads(sys.stdin.buffer.read())  # noqa: S301 - the parent's own
    if request["task"] == "names":
        # Nothing of a sender's is read: the runtime is loaded and its names
        # written out. Held all the same, to an address space and a processor
        # time the parent names outright: loading the library is the work.
        with contextlib.suppress(OSError, AttributeError):
            os.nice(request["nice"])
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_AS, (request["memory"], request["memory"]))
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_CPU, (request["cpu"], request["cpu"] + _GRACE))
        sys.stdout.write(json.dumps(answer(request)))
        sys.stdout.flush()
        return 0
    hand_domains(request.get("domains") or ())
    if request["task"] in _FLATTENING:
        # A script is written on the runtime's names, handed over: loading the
        # runtime here would load the modelling library, seconds of every
        # reading and hundreds of megabytes.
        hand_runtime_names(request["runtime"])
    with contextlib.suppress(OSError, AttributeError):
        os.nice(request["nice"])
    most = _limit(request["memory"], request["cpu"])
    if not may_read(most, request["unlimited"]):
        found: dict[str, Any] = {"ok": False, "kind": "unlimited"}
    else:
        try:
            found = answer(request)
        except MemoryError:
            found = {"ok": False, "kind": "memory"}
    peak = _peak()
    refused = not found["ok"] or found.get("passed") is False
    if refused and most is not None and peak is not None and peak >= most - _NEAR:
        found = {"ok": False, "kind": "memory"}
    found["kernel"] = "build123d" in sys.modules
    sys.stdout.write(json.dumps(found))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
