"""Static validation of generated code before execution.

Enforces the policy in :mod:`cadless.api_subset` via an AST walk — no code is
executed. Checks:
  * imports name an allow-listed module exactly -- no submodule, no relative
    import -- and a name taken from build123d or copy is one reviewed for
    scripts, never a private, banned, dunder or withheld one,
  * no banned builtin, dunder or withheld build123d name anywhere a name is
    written: a variable, a function, a parameter, a keyword, an import alias,
    a ``global`` or ``nonlocal``, an exception handler or a type parameter,
  * no builtin outside the scripts' allow-list read where the script does not
    define that name itself,
  * no dunder or private (``_x``) attribute, none of the interpreter's frame,
    generator, coroutine, traceback or code attributes, no method that looks
    attributes up from text, and no other refused or withheld attribute,
  * no attribute set or deleted but the few a script may write,
  * no class definitions and no ``match`` statements,
  * the script assigns the required ``result`` variable.

This is a *static* gate, on names alone. It pairs with the restricted namespace
scripts run in, and neither holds without the other: the namespace cannot take
back a frame a script reaches by attribute, and the gate cannot know which of a
module's names hold other modules.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field

from cadless.api_subset import (
    BANNED_NAMES,
    BUILD123D_REVIEWED,
    BUILD123D_WITHHELD,
    COPY_NAMES,
    INTERNALS_ATTRIBUTE_PREFIXES,
    REFUSED_ATTRIBUTES,
    RESULT_VARIABLE,
    SCRIPT_BUILTINS,
    STRING_LOOKUP_ATTRIBUTES,
    WRITABLE_ATTRIBUTES,
    is_module_allowed,
)

_WITHHELD = "build123d's file, network and font functions are not available"
_WRITABLE = ", ".join(f".{name}" for name in sorted(WRITABLE_ATTRIBUTES))

# What a script may take by name from a module it is not handed whole. math's
# public names are all plain numbers and functions, so it needs no list.
_NAMES_FROM = {"build123d": BUILD123D_REVIEWED - BUILD123D_WITHHELD, "copy": COPY_NAMES}

# The builtins of the interpreter running the gate, less the ones scripts get.
_UNAVAILABLE_BUILTINS = frozenset(dir(builtins)) - SCRIPT_BUILTINS


@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:  # allow `if validate_code(...):`
        return self.ok


#: The most keyword arguments one call may pass, in a script longer than
#: :data:`KEYWORDS_UNCOUNTED_WITHIN`. Compiling a call checks each keyword
#: against every one before it, so one call of tens of thousands holds the
#: build worker for most of a minute before a line of the script has run.
MOST_KEYWORDS = 255

#: The length, in characters, within which a script's calls are not counted:
#: what one script could hold before a recipe could hold more, so that nothing
#: the gate passed then is refused now.
KEYWORDS_UNCOUNTED_WITHIN = 256 * 1024


def _assigns_result(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        elif isinstance(node, ast.NamedExpr):
            targets = [node.target]
        for t in targets:
            if isinstance(t, ast.Name) and t.id == RESULT_VARIABLE:
                return True
            # tuple unpacking: result, x = ...
            if isinstance(t, (ast.Tuple, ast.List)):
                for elt in t.elts:
                    if isinstance(elt, ast.Name) and elt.id == RESULT_VARIABLE:
                        return True
    return False


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _names_written(node: ast.AST) -> list[str]:
    """The identifiers ``node`` writes, attribute names and module paths aside."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, ast.keyword):
        return [node.arg] if node.arg else []
    if isinstance(node, ast.alias):
        return [node.asname] if node.asname else []
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return list(node.names)
    if isinstance(node, ast.ExceptHandler):
        return [node.name] if node.name else []
    if isinstance(node, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)):
        return [node.name]
    return []


def _names_bound(tree: ast.Module) -> set[str]:
    """Every name the script itself binds, in any scope.

    Scope is not tracked: a name bound anywhere counts as the script's own
    everywhere. That errs toward letting a builtin's name through, and a builtin
    let through here still meets the namespace, which does not have it.
    """
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.alias):
            bound.add(node.asname or node.name.split(".", 1)[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return bound


def _annotation_names(tree: ast.Module) -> set[int]:
    """The ``id`` of every name inside an annotation.

    Scripts are compiled with annotations postponed, so a name there is never
    looked up: the builtins rule has nothing to guard in one.
    """
    annotations: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns:
            annotations.append(node.returns)
        elif isinstance(node, (ast.arg, ast.AnnAssign)) and node.annotation:
            annotations.append(node.annotation)
    return {
        id(name)
        for annotation in annotations
        for name in ast.walk(annotation)
        if isinstance(name, ast.Name)
    }


def _name_reason(name: str) -> str | None:
    if name in BANNED_NAMES:
        return f"banned name: {name}"
    if _is_dunder(name):
        return f"dunder name: {name}"
    if name in BUILD123D_WITHHELD:
        return f"withheld name: {name} ({_WITHHELD})"
    return None


def attribute_refusal(attr: str) -> str | None:
    """Why the gate refuses a script writing ``.attr``, or ``None`` where it does not."""
    if _is_dunder(attr):
        return f"dunder attribute access: .{attr}"
    if attr.startswith("_"):
        return f"private attribute access: .{attr}"
    if attr.startswith(INTERNALS_ATTRIBUTE_PREFIXES):
        return f"interpreter-internals attribute access: .{attr}"
    if attr in STRING_LOOKUP_ATTRIBUTES:
        return f"string-driven attribute lookup: .{attr} (build text with an f-string instead)"
    if attr in REFUSED_ATTRIBUTES:
        return f"attribute not available to scripts: .{attr}"
    if attr in BUILD123D_WITHHELD:
        return f"withheld attribute: .{attr} ({_WITHHELD})"
    return None


def _import_reasons(node: ast.Import | ast.ImportFrom) -> list[str]:
    if isinstance(node, ast.Import):
        return [
            f"disallowed import: {alias.name}"
            for alias in node.names
            if not is_module_allowed(alias.name)
        ]
    module = "." * node.level + (node.module or "")
    if node.level or not is_module_allowed(module):
        return [f"disallowed import: from {module}"]
    offered = _NAMES_FROM.get(module)
    reasons = []
    for alias in node.names:
        if alias.name == "*":
            continue
        reason = _name_reason(alias.name)
        if reason:
            reasons.append(reason)
        elif alias.name.startswith("_"):
            reasons.append(f"private import: {alias.name} from {module}")
        elif offered is not None and alias.name not in offered:
            reasons.append(f"not available to scripts: {alias.name} from {module}")
    return reasons


def validate_code(code: str) -> ValidationResult:
    """Return a ValidationResult; ok=False with reasons if the policy is violated."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return ValidationResult(ok=False, reasons=[f"syntax error: {exc.msg} (line {exc.lineno})"])
    # Refused rather than raised, all three: a gate that cannot read a script has
    # not passed it.
    except RecursionError:
        return ValidationResult(ok=False, reasons=["syntax error: nested too deeply to check"])
    except MemoryError:
        return ValidationResult(ok=False, reasons=["syntax error: too large to check"])
    except ValueError as exc:
        # Text the parser cannot encode, such as a lone surrogate.
        return ValidationResult(ok=False, reasons=[f"syntax error: unreadable source ({exc})"])

    reasons: list[str] = []
    wide = len(code) > KEYWORDS_UNCOUNTED_WITHIN
    bound = _names_bound(tree)
    annotated = _annotation_names(tree)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            reasons.extend(_import_reasons(node))
        elif isinstance(node, ast.Attribute):
            reason = attribute_refusal(node.attr)
            if reason:
                reasons.append(reason)
            elif not isinstance(node.ctx, ast.Load) and node.attr not in WRITABLE_ATTRIBUTES:
                reasons.append(
                    f"attribute write not allowed: .{node.attr} (a script sets only "
                    f"{_WRITABLE}; build new geometry instead of changing an object)"
                )
        elif isinstance(node, ast.ClassDef):
            reasons.append("class definitions are not allowed (write functions instead)")
        elif isinstance(node, ast.Match):
            reasons.append("match statements are not allowed (use if/elif instead)")
        elif isinstance(node, ast.Call) and wide and len(node.keywords) > MOST_KEYWORDS:
            reasons.append(
                f"a call passes {len(node.keywords)} keyword arguments, and one in a script of "
                f"this size passes at most {MOST_KEYWORDS} (pass a dict instead)"
            )
        for name in _names_written(node):
            reason = _name_reason(name)
            if reason:
                reasons.append(reason)
            elif (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and name in _UNAVAILABLE_BUILTINS
                and name not in bound
                and id(node) not in annotated
            ):
                reasons.append(f"builtin not available to scripts: {name}")

    if not _assigns_result(tree):
        reasons.append(f"missing required `{RESULT_VARIABLE}` assignment")

    return _deduplicated(reasons)


def _deduplicated(reasons: list[str]) -> ValidationResult:
    """The result ``reasons`` give, each said once, in the order first said."""
    seen: set[str] = set()
    deduped = [r for r in reasons if not (r in seen or seen.add(r))]
    return ValidationResult(ok=not deduped, reasons=deduped)


# ---- the closed-recipe gate ----------------------------------------------------

_SETS = (
    "sets are not allowed in a recipe: a set of shapes is in the order of where each is in memory"
)
_REPR = "an object's repr is not allowed in a recipe: it shows where the object is in memory"

#: An f-string field's conversions that write an object's repr.
_REPR_CONVERSIONS = frozenset({ord("r"), ord("a")})


def _formats_a_repr(text: str) -> bool:
    """Whether ``text``, read as the ``%`` operator reads a format, holds a ``%r`` or ``%a``.

    One flagged with a space is not taken for one: the operator reads "50% and"
    as a ``%a``, and so would the gate, of every recipe's prose.

    Read once from the left, each spec past its key, flags, width, precision
    and length, as the operator reads them: a pattern searched for from every
    ``%`` reads the rest of the text again from each, which on a recipe's text
    is the gate's whole run, on a worker holding the only build.
    """
    at, end = 0, len(text)
    while (at := text.find("%", at) + 1) > 0:
        if text.startswith("(", at):
            # A key ends at the parenthesis that closes it, as the operator counts them.
            depth, at = 1, at + 1
            while at < end and depth:
                depth += {"(": 1, ")": -1}.get(text[at], 0)
                at += 1
        flagged = at
        while at < end and text[at] in "-#0 +":
            at += 1
        # As prose reads: "50% and" is a space-flagged %a to the operator.
        spaced = " " in text[flagged:at]
        for _ in range(2):  # the width, then the precision past a dot
            if text.startswith("*", at):
                at += 1
            else:
                while at < end and text[at] in "0123456789":
                    at += 1
            if not text.startswith(".", at):
                break
            at += 1
        if at < end and text[at] in "hlL":
            at += 1
        if at < end and text[at] in "ra" and not spaced:
            return True
        at += 1
    return False


def validate_recipe(source: str) -> ValidationResult:
    """The code gate, then the rules a leaf's recipe keeps so that one key builds one solid.

    A recipe is keyed by its text and its params alone, so nothing it does may
    depend on what else ran before it or on where its objects sit in memory: no
    ``global`` or ``nonlocal``; no ``repr`` of an object, by name, by an
    f-string's ``!r`` or ``!a``, or by a ``%r`` or ``%a`` in any text or bytes
    the recipe writes; and no set, by name, display or comprehension, which orders shapes
    by their place in memory. It must have a canonical form, one ``params``
    literal among it, as its key needs. That ``result`` is exactly one solid is
    the run's to find, not this gate's.

    Not refused, since the gate cannot tell an object from a number: text made
    from an object by ``str``, ``format``, ``%s`` or a plain f-string field; a
    format the recipe puts together as it runs; and a set made by an operator on
    a dict's keys or items. Nor a ``%r`` or ``%a`` flagged with a space, which
    the gate cannot tell from prose such as "50% and". A recipe that builds from
    one can still build otherwise under one key.
    """
    reasons = list(validate_code(source).reasons)
    if reasons:
        return _deduplicated(reasons)
    # Lazily: only a recipe is keyed, and the code gate runs on every script.
    from cadless.item_key import ItemKeyError, canonical_recipe  # noqa: PLC0415

    try:
        canonical_recipe(source)
    except ItemKeyError as refused:
        reasons.append(f"the recipe has no canonical form: {refused}")
    # The code gate parsed it, so it parses.
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            reasons.append("global and nonlocal are not allowed in a recipe")
        elif (
            (isinstance(node, ast.Name) and node.id == "repr")
            or (isinstance(node, ast.FormattedValue) and node.conversion in _REPR_CONVERSIONS)
            or (
                isinstance(node, ast.Constant)
                and isinstance(node.value, (str, bytes))
                # Bytes format by the same grammar, %a writing ascii() and %r its alias.
                and _formats_a_repr(
                    node.value.decode("latin-1") if isinstance(node.value, bytes) else node.value
                )
            )
        ):
            reasons.append(_REPR)
        elif isinstance(node, (ast.Set, ast.SetComp)) or (
            isinstance(node, ast.Name) and node.id in {"set", "frozenset"}
        ):
            reasons.append(_SETS)
    return _deduplicated(reasons)
