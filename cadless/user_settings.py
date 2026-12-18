"""User-editable runtime settings, JSON-backed.

A small settings layer the Settings UI writes through so a user can pick an LLM
provider, enter API keys, and set model overrides at runtime — persisted to
``<data_dir>/settings.json`` and applied without a restart.

Precedence is **environment variable > saved settings.json > code default**: a
value explicitly present in the environment at process start is never overwritten
by the saved file (protects operators who configure via env/.env). API keys are
not part of :class:`cadless.config.Settings` — the vendor SDKs read them
straight from ``os.environ`` — so applying a key means writing ``os.environ``;
the SDK clients are lazy and ``build_provider()`` runs per request, so the next
request picks the new key up with no cache to invalidate. Non-secret ``CADLESS_*``
fields are applied by mutating the shared ``settings`` singleton in place
(pydantic v2 models are mutable), which every ``from cadless.config import
settings`` reader sees immediately.

Keys are never returned or logged: :func:`status` reports only whether a key is
set and where it came from, never its value.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

from cadless.config import settings
from cadless.held_files import held_dir, replace
from cadless.model_profiles import PROFILES
from cadless.printer_profile import PRINTER_PROFILE_LIMITS, saved_height
from cadless.printing import AddressRefused, refuse_public_literal

# Non-secret UI field -> environment variable (CADLESS_*) it corresponds to.
_PLAIN_FIELDS: dict[str, str] = {
    "provider": "CADLESS_LLM_PROVIDER",
    "orchestrator_model": "CADLESS_ORCHESTRATOR_MODEL",
    "codegen_model": "CADLESS_CODEGEN_MODEL",
    "aws_region": "CADLESS_AWS_REGION",
}
# Non-secret UI field -> Settings attribute mutated in place for no-restart apply.
_SETTINGS_ATTR: dict[str, str] = {
    "provider": "llm_provider",
    "orchestrator_model": "orchestrator_model",
    "codegen_model": "codegen_model",
    "aws_region": "aws_region",
}
# Engine tuning knobs. Same no-restart apply as the plain fields, but **never
# exported to the environment**: generated code runs in a subprocess whose
# environment (`cadless/child_launch.py`) is this process's, less most of its PYTHON*
# settings, so everything else exported here reaches the process that executes
# untrusted geometry. A vendor key earns that export because the SDK has no other
# way to receive it; a tuning value earns nothing by it, and the child has no use
# for one.
#
# Each still names a variable, because an operator may pin one at launch and env
# must keep winning. The name is derived rather than spelled out: `Settings` is a
# pydantic ``BaseSettings`` with ``env_prefix="CADLESS_"``, so this is exactly the
# variable it already reads for that field — writing the names by hand would be a
# second copy of a rule that already exists.
_TUNING_FIELDS: dict[str, str] = {
    field: f"CADLESS_{field.upper()}"
    for field in (
        "rag_top_k",
        "rag_similarity_floor",
        "rag_success_weight",
        "rag_require_tag_overlap",
        "bedrock_temperature",
        "forge_temperature",
        "vlm_model_slug",
        "bedrock_model_slug",
        "bedrock_fast_model_slug",
    )
}
# A knob's UI name is its Settings attribute, so the mapping is the identity.
_SETTINGS_ATTR.update({field: field for field in _TUNING_FIELDS})

# Inclusive bounds, each taken from how the value is consumed rather than taste:
#
# * ``rag_similarity_floor`` is compared against a cosine similarity, so outside
#   [0, 1] it stops filtering and silently becomes all-or-nothing.
# * ``rag_success_weight`` is the ``w`` in ``similarity + w * success_score``
#   with ``success_score`` in [0, 1) (:func:`cadless.rag.blended_score`). At
#   ``w >= 1`` the success signal can outrank similarity outright, which is not
#   the "similarity-first, breaks near-ties" ranking that module documents.
# * The temperature bound is the **intersection** of what the vendor APIs accept,
#   not their union: one field is read by all three adapters
#   (``providers/{anthropic,bedrock,openai}.py``) and two of them send it to
#   Claude, whose Messages API rejects anything above 1.0 with a 400. The default
#   provider is ``anthropic`` (``config.py:101``), so a union bound would let an
#   unauthenticated caller persist a value that breaks generation outright.
# * ``rag_top_k``'s ceiling is a **typo guard, not an intrinsic limit** — there
#   is no natural maximum, but ``rag.py`` pulls a candidate pool of ``top_k * 4``
#   and every retained example goes into the prompt, so a slipped digit is
#   expensive. Its floor is 0 because ``rag.py`` already treats ``<= 0`` as the
#   no-retrieval path: zero is a setting, and only a negative is a mistake.
_RANGES: dict[str, tuple[float, float]] = {
    "rag_top_k": (0, 50),
    "rag_similarity_floor": (0.0, 1.0),
    "rag_success_weight": (0.0, 1.0),
    "bedrock_temperature": (0.0, 1.0),
    "forge_temperature": (0.0, 1.0),
}
# Knobs whose value must be a whole number. `_RANGES` alone would accept 3.7 for
# a count, and the config layer stores what it is given.
_INT_FIELDS: frozenset[str] = frozenset({"rag_top_k"})
_BOOL_FIELDS: frozenset[str] = frozenset({"rag_require_tag_overlap"})
# Knobs naming a model. `resolve_model_id` is a bare `PROFILES[slug]`, so an
# unknown slug is accepted here and raises KeyError later, on the next
# generation — and `clear()` refuses non-secret fields, so there is no way back
# through the API. `validate` already catches this class at save time for the
# orchestrator/codegen models; these were exposed without the same guard.
_SLUG_FIELDS: frozenset[str] = frozenset(
    {"vlm_model_slug", "bedrock_model_slug", "bedrock_fast_model_slug"}
)

# Tier B: knobs that multiply what one turn spends. The settings endpoint has no
# authentication (see backend/routers/settings.py), so letting an unauthenticated
# caller raise these is a cost-exhaustion vector, not a matter of taste. They are
# settable only when an operator opts in at launch — a deployment boundary rather
# than a UI affordance, because anything the interface hides is still one curl
# away. The gate is read once, here, so a request cannot flip it.
_ADVANCED_GATE = "CADLESS_SETTINGS_ADVANCED"


# A build that hosts more than one person takes its settings from its launch
# environment, not from whoever happens to be connected. This is the Tier B
# reasoning one step further: there, the endpoint having no authentication made
# *raising spend* a vector; here it makes the whole write one. ``settings.json``
# is a single file for the installation, so a visitor who changes a model, a
# budget or a key changes it for everybody at once — and the credential they
# would be writing is the installation's, which the next generation anybody runs
# then spends.
#
# The gate is ``require_identity`` rather than a variable of its own. It already
# means "this build hosts more than one person"; ``cadless/config.py`` already
# calls it a launch decision and says it is deliberately not settable through
# this endpoint; and the two have to move together, because identity without
# this leaves every signed-in visitor able to write the installation's
# credentials. Named here only so the refusal can say what to look for.
#
# Written out rather than derived, unlike `_TUNING_FIELDS` above. Deriving it
# would still spell the field name as a literal — there is no cheap way to get
# an attribute's name as a symbol — so it would be the same second copy in a
# less readable shape. What actually keeps this honest is that a wrong name here
# changes only the sentence an operator reads, never what is refused.
_IDENTITY_GATE = "CADLESS_REQUIRE_IDENTITY"


def _env_flag(name: str) -> bool:
    """Read an environment variable as a boolean.

    Bare truthiness would read ``"false"`` and ``"0"`` as on — the two values an
    operator is most likely to write precisely to record that a gate is off. A
    security boundary that opens when someone writes ``=false`` is worse than no
    boundary, because it is believed to be closed.
    """
    return os.environ.get(name, "").strip().lower() not in ("", "0", "false", "no", "off")


_ADVANCED_ENABLED: bool = _env_flag(_ADVANCED_GATE)
_TIER_B_FIELDS: dict[str, str] = {
    field: f"CADLESS_{field.upper()}"
    for field in (
        "vlm_critique_enabled",
        "vlm_critique_view_count",
        "forge_enabled",
        "forge_candidate_count",
        "forge_min_n",
        "forge_max_n",
        "repair_max_attempts",
        "bedrock_max_tokens",
        "assembly_max_tokens",
        "edit_max_tokens",
        # Gated for a different reason than the rest of this tier: it does not
        # multiply spend, it turns on the bed-split brief, the hardest request in
        # the prompt for the model to get right, so the switch stays behind the
        # same launch gate.
        "assembly_enabled",
    )
}
_TUNING_FIELDS.update(_TIER_B_FIELDS)
_SETTINGS_ATTR.update({field: field for field in _TIER_B_FIELDS})
_BOOL_FIELDS |= {"vlm_critique_enabled", "forge_enabled", "assembly_enabled"}
_INT_FIELDS |= {
    "vlm_critique_view_count",
    "assembly_max_tokens",
    "edit_max_tokens",
    "bedrock_max_tokens",
    "repair_max_attempts",
    "forge_candidate_count",
    "forge_min_n",
    "forge_max_n",
}
# What each gated knob was set to when this process started — the environment's
# value where one was pinned, the shipped default otherwise. Read once, here,
# for the same reason the gate itself is: a saved value must not be able to move
# the line it is measured against.
_LAUNCH_BASELINE: dict[str, object] = {
    _SETTINGS_ATTR.get(field, field): getattr(settings, _SETTINGS_ATTR.get(field, field), None)
    for field in _TIER_B_FIELDS
}
# Upper bounds here are what the source already calls them: forge_max_n exists to
# "cap the cost blast-radius of one turn", so these are that cap's own cap.
# repair_max_attempts' floor is not invented either — pipeline.py runs
# `max(1, repair_max_attempts)`, so below 1 was already coerced.
_RANGES.update(
    {
        "forge_candidate_count": (1, 10),
        "forge_min_n": (2, 10),  # config: "a race needs >=2 samples to be a race"
        "forge_max_n": (2, 10),
        "repair_max_attempts": (1, 10),
        "bedrock_max_tokens": (1, 64_000),
        "assembly_max_tokens": (1, 64_000),
        "edit_max_tokens": (1, 64_000),
        # A literal rather than the renderer's own count, so that importing the
        # settings layer does not drag numpy and Pillow in behind it.
        "vlm_critique_view_count": (1, 7),
    }
)
# Secret UI field -> environment variable the vendor SDK reads it from. A
# credential no vendor SDK reads still gets the same treatment: env-over-file
# precedence, and never echoed back.
_SECRET_FIELDS: dict[str, str] = {
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "openai_api_key": "OPENAI_API_KEY",
    "aws_access_key_id": "AWS_ACCESS_KEY_ID",
    "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
    "aws_session_token": "AWS_SESSION_TOKEN",
}
_ALL_FIELDS: dict[str, str] = {**_PLAIN_FIELDS, **_TUNING_FIELDS, **_SECRET_FIELDS}

# Secrets that are read back through :func:`secret` rather than exported. An
# operator may still pin one in the environment — that is why each still names a
# variable — but saving one must not put it there: the code-execution subprocess
# is handed this process's environment (`cadless/child_launch.py`), so every
# exported value is inherited by the child that runs generated code. The vendor SDKs have no other
# way to receive a key, which is what buys them the export; a client handed its
# credential directly gains nothing from one and belongs here instead. Empty in
# this build, because every credential it ships is read by a vendor SDK.
_FILE_ONLY_SECRETS: frozenset[str] = frozenset()

# Saved state that is neither configuration nor secret: it persists in the same
# file but maps to no environment variable and no Settings attribute, so it is
# stored and reported without being applied to the running process.
#
# `printer_address` is here rather than among the plain fields for the reason
# the plain fields are exported at all: those name a variable because something
# downstream reads one. Nothing reads a printer's address from the environment
# -- `cadless/printing.py` is handed it -- and exporting it would put the
# address of a device on the operator's network into the environment that
# `cadless/child_launch.py` hands to generated code.
#: The printer's own measurements, saved beside ``printer_address`` and for the
#: same reason: nothing downstream reads them from the environment --
#: ``cadless/slicing.py`` is handed them -- and exporting them would put them in
#: the environment ``cadless/child_launch.py`` gives to generated code.
#:
#: The ranges are `cadless.printer_profile.PRINTER_PROFILE_LIMITS`, imported rather than
#: restated. That module owns them because it owns the units, the defaults and
#: the flags they become; this one owns refusing a value at the input, so that
#: the reader is told there rather than after waiting for a slicer to run and
#: reading a message about print volumes. Two tables would drift silently.
_SAVED_ONLY_FIELDS: tuple[str, ...] = ("printer_address", *PRINTER_PROFILE_LIMITS)

PROVIDERS: tuple[str, ...] = ("bedrock", "anthropic", "openai")

# Managed env vars that were explicitly set at process start. These win over the
# saved file for the life of the process (env > file precedence). Recomputed once
# at import; tests override it to simulate different launch environments.
_ENV_AT_START: frozenset[str] = frozenset(
    field for field, env in _ALL_FIELDS.items() if os.environ.get(env)
)


def _settings_path():
    return settings.data_dir / "settings.json"


def load() -> dict[str, Any]:
    """Return the saved settings dict (``{}`` if absent or unreadable)."""
    try:
        return json.loads(_settings_path().read_text())
    except (FileNotFoundError, ValueError):
        return {}


def _write(data: dict[str, Any]) -> None:
    path = _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # The data directory is the operator's to place, a link of theirs included,
    # so it is resolved once and held, and no name in it is followed. Readable
    # by its owner alone: it can hold provider keys.
    with held_dir(path.parent.resolve()) as held:
        replace(held, path.name, json.dumps(data, indent=2, sort_keys=True).encode(), 0o600)


def _current_plain() -> dict[str, Any]:
    """The current effective non-secret values, read from the live singleton."""
    return {field: getattr(settings, attr) for field, attr in _SETTINGS_ATTR.items()}


def _effective_after(patch: dict[str, Any]) -> dict[str, Any]:
    eff = _current_plain()
    for field in _PLAIN_FIELDS:
        # Presence, not truthiness — same reason as :func:`_source`. ``save``
        # has already dropped ``None``/``""`` before validation sees the patch.
        if field in patch:
            eff[field] = patch[field]
    return eff


def _refuse_a_hosted_write(patch: dict[str, Any]) -> None:
    """Raise while this build hosts more than one person and a write was asked for.

    Read live rather than snapshotted at import, unlike the Tier B gate. That one
    reads ``os.environ`` and had to be pinned so a request could not flip it;
    this one reads a settings field that no request can reach — it is in none of
    the field maps and the endpoint's model forbids what it does not name — so
    there is nothing to pin, and reading it where it is used keeps the rule and
    its condition in one place.

    An empty patch is not a write. Every field on the endpoint's model is
    optional and dropped when unset, so a body of ``{}`` is reachable, and
    answering an error to a request that asked for nothing would report a
    refusal where nothing was refused.

    The message names no field and echoes no value: the engine writes the text
    of what is raised here into a log line, and the caller already knows what it
    sent.
    """
    if not patch or not settings.require_identity:
        return
    raise ValueError(
        "this build hosts more than one person, so its settings are a launch "
        f"decision rather than a request one ({_IDENTITY_GATE} is set); "
        "change them in the launch environment and restart"
    )


def validate(patch: dict[str, Any]) -> None:
    """Raise ``ValueError`` on an unusable provider/model combination.

    Mirrors the openai adapter's fail-fast (``providers/openai.py`` ``_check_model``,
    same ``PROFILES`` membership rule): when the effective provider is openai the
    orchestrator/codegen models must be OpenAI ids, not the Claude-slug defaults, or
    generation 404s. Surfaced here so the UI shows a readable error at save time.

    A hosted build is refused first, before any of that is looked at, so a caller
    it will not serve learns nothing from the shape of the answer about what
    would have been valid.
    """
    _refuse_a_hosted_write(patch)
    provider = patch.get("provider")
    if provider is not None and provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose one of {', '.join(PROVIDERS)}")
    effective = _effective_after(patch)
    if effective.get("provider") == "openai":
        for field in ("orchestrator_model", "codegen_model"):
            model = effective.get(field)
            if not model or model in PROFILES or str(model).startswith("claude-"):
                raise ValueError(
                    f"{field}={model!r} is a Bedrock/Claude model; when provider=openai, set "
                    f"{_PLAIN_FIELDS[field]} to an OpenAI model id (e.g. 'gpt-4o')"
                )
    _validate_printer_address(patch)
    _validate_printer_profile(patch)
    _validate_knobs(patch)


def _validate_printer_address(patch: dict[str, Any]) -> None:
    """Refuse a printer address that is plainly off the local network.

    Only the literal case is settled here. Resolving a name would make saving
    settings wait on DNS, and `cadless/printing.py` applies the same rule to
    whatever the name resolves to at the moment it dials -- so nothing reaches
    the wire unchecked either way.
    """
    address = patch.get("printer_address")
    if address is None:
        return
    try:
        refuse_public_literal(str(address))
    except AddressRefused as exc:
        raise ValueError(str(exc)) from exc


def _validate_printer_profile(patch: dict[str, Any]) -> None:
    """Refuse a printer measurement that cannot be acted on, and store it as a number.

    The value is checked rather than the spelling: whatever arrives is coerced
    the way :func:`cadless.slicing.profile_from_settings` will coerce it, and the
    *result* is what has to be finite and inside the range. Checking the input's
    type instead would pass a string that later reads as a bed of zero.

    It also **writes the coerced number back into the patch**, which is why this
    is not purely a validator. A Python caller can pass ``"300"``; stored as
    text it goes onto the wire against a typed field, renders as an empty box,
    and is silently used by the slicer anyway -- the panel saying nothing is set
    while the printer is cut for 300 mm.

    The `bool` guard protects this entry point only: the request model declares
    these `float`, so pydantic turns a JSON `true` into `1.0` before anything
    here sees it.
    """
    for field, (low, high) in PRINTER_PROFILE_LIMITS.items():
        if field not in patch:
            continue
        raw = patch[field]
        # `bool` is an `int`, and `True` would otherwise be a 1 mm nozzle.
        if isinstance(raw, bool):
            raise ValueError(f"{field}={raw!r} is not a measurement")
        try:
            value = float(raw)
        except OverflowError:
            raise ValueError(f"{field} is too large a number") from None
        except (TypeError, ValueError):
            raise ValueError(f"{field}={raw!r} is not a number") from None
        if not math.isfinite(value):
            raise ValueError(f"{field}={raw!r} is not a finite number")
        if not low <= value <= high:
            raise ValueError(f"{field}={raw!r} is outside the usable range {low} to {high}")
        patch[field] = value


def _raises_spend(field: str, value: Any) -> bool:
    """Whether setting ``field`` to ``value`` costs more than it does now.

    Used only by the Tier B gate, which exists to stop an unauthenticated caller
    raising the bill. Anything this cannot compare is treated as a raise, so an
    unexpected type fails closed rather than slipping past the gate.
    """
    attr = _SETTINGS_ATTR.get(field, field)
    current = getattr(settings, attr, None)
    # Returning a knob to the value this installation started on is never a
    # raise, whatever the comparison says. Without it the gate is a one-way door
    # for any knob whose default is the expensive side: an ungated caller may
    # turn it down and can then never put it back, leaving the shipped behaviour
    # unreachable for exactly the people the gate is not aimed at.
    #
    # The baseline is the launch value rather than the code default, because an
    # operator who deliberately configured a lower ceiling has not asked for it
    # to be raisable back to the shipped one by a request.
    if attr in _LAUNCH_BASELINE and value == _LAUNCH_BASELINE[attr]:
        return False
    if isinstance(value, bool) or isinstance(current, bool):
        return bool(value) and not bool(current)
    if isinstance(value, int | float) and isinstance(current, int | float):
        return value > current
    return True


def _validate_knobs(patch: dict[str, Any]) -> None:
    """Reject a knob that is the wrong type or outside its usable range.

    The API layer already types the body, but :func:`save` is callable from
    Python too, so the guard lives with the rule it enforces rather than with
    one of its callers.
    """
    if not _ADVANCED_ENABLED:
        # The gate blocks *raising* spend, not touching the field. Refusing
        # "turn forge off" would leave whoever enabled it with no way back —
        # `clear()` covers only secrets — and stopping a caller from spending
        # less was never the point.
        raised = sorted(
            f for f in _TIER_B_FIELDS.keys() & patch.keys() if _raises_spend(f, patch[f])
        )
        if raised:
            # Spend is the usual reason to be behind this gate but not the only
            # one, so the sentence names the union rather than asserting the one
            # that does not apply. A field gated for reliability told the reader
            # it would cost them money, which is a different thing to weigh.
            raise ValueError(
                f"{', '.join(raised)} would raise what a single turn spends, or turn on "
                f"a request the model gets right least often, so it is settable only when "
                f"{_ADVANCED_GATE} is set in the launch environment"
            )
    for field in _BOOL_FIELDS & patch.keys():
        if not isinstance(patch[field], bool):
            raise ValueError(f"{field}={patch[field]!r} must be true or false")
    for field in _SLUG_FIELDS & patch.keys():
        slug = patch[field]
        if slug not in PROFILES:
            raise ValueError(
                f"{field}={slug!r} is not a known model slug; choose one of "
                f"{', '.join(sorted(PROFILES))}"
            )
    for field in _INT_FIELDS & patch.keys():
        value = patch[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field}={value!r} must be a whole number")
    for field, (low, high) in _RANGES.items():
        if field not in patch:
            continue
        value = patch[field]
        # `isinstance(True, int)` is True, so a bare numeric check would quietly
        # accept a boolean as 1 and store a type the reader does not expect.
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{field}={value!r} must be a number")
        if not low <= value <= high:
            raise ValueError(f"{field}={value!r} is outside the accepted range [{low}, {high}]")


def _apply(data: dict[str, Any]) -> None:
    """Apply settings to the running process, honouring env-at-start precedence."""
    for field, value in data.items():
        if field not in _ALL_FIELDS or field in _ENV_AT_START:
            continue  # unknown field, or env pinned it at launch — leave it
        if field in _FILE_ONLY_SECRETS:
            continue  # read back through secret(); never exported to children
        if field in _TIER_B_FIELDS and not _ADVANCED_ENABLED and _raises_spend(field, value):
            # Closing the gate has to withdraw what it granted. Validation runs
            # on save, but the file outlives the launch that allowed it, and
            # `apply_startup` replays that file on every boot — so without this,
            # an operator who removes the variable would find the raised value
            # still live. Only a raise is skipped: a saved value that spends less
            # is still applied, or turning a knob off would not stick either.
            continue
        if field not in _TUNING_FIELDS:
            # Knobs reach their readers through the singleton alone — see the
            # _TUNING_FIELDS note on what inherits this environment.
            os.environ[_ALL_FIELDS[field]] = str(value)
        attr = _SETTINGS_ATTR.get(field)
        if attr is not None:
            setattr(settings, attr, value)


def apply_startup() -> None:
    """Apply the saved settings at process start (env precedence honoured)."""
    _apply(load())


def _source(field: str, saved: dict[str, Any]) -> str:
    if field in _ENV_AT_START:
        return "env"
    # Presence, not truthiness: a knob saved as ``False`` or ``0`` is a value
    # somebody chose, and reporting it as "default" would tell the UI the
    # opposite of what the file says. ``save`` never writes ``None``, so this
    # only forgives a hand-edited file.
    if saved.get(field) is not None:
        return "saved"
    return "unset" if field in _SECRET_FIELDS else "default"


def source(field: str) -> str:
    """Where a field's current value comes from: ``env``, ``saved``, or neither.

    The same answer :func:`status` reports, for callers that need one field
    rather than a snapshot — an environment-pinned secret carries none of the
    state saved alongside a value this process stored itself.
    """
    return _source(field, load())


def status() -> dict[str, Any]:
    """A masked snapshot for the UI. Never includes a secret's value."""
    saved = load()
    out: dict[str, Any] = {"providers": list(PROVIDERS)}
    for field in (*_PLAIN_FIELDS, *_TUNING_FIELDS):
        out[field] = getattr(settings, _SETTINGS_ATTR[field])
        out[f"{field}_source"] = _source(field, saved)
    out["secrets"] = {
        field: {
            "set": bool(os.environ.get(env)) or bool(saved.get(field)),
            "source": _source(field, saved),
        }
        for field, env in _SECRET_FIELDS.items()
    }
    for field in _SAVED_ONLY_FIELDS:
        out[field] = saved.get(field)
    # As it is read rather than as the file holds it: the panel sends every box
    # back when it saves, and a height shown past the slicer's ceiling would
    # have every later save refused.
    held = saved_height(saved)
    if held is not None:
        out["printer_max_height"] = held
    return out


def save(patch: dict[str, Any]) -> dict[str, Any]:
    """Validate, persist, then apply a settings patch. Returns the masked status.

    Blank/omitted values are ignored (this endpoint sets values; it does not clear
    them). Validation runs before anything is written, so a rejected patch leaves
    both the file and the running process untouched.

    A patch with nothing left in it writes nothing, and that is a correctness
    rule rather than an optimisation. Every field on the endpoint's model is
    optional, so ``{}`` is reachable — and without this line it still reached
    ``_write``, which creates the file where none existed and, because
    :func:`load` answers ``{}`` for a file it cannot parse, **truncates a corrupt
    or hand-edited one**. On a build that refuses writes because it hosts more
    than one person, that was an unauthenticated caller destroying the
    installation's saved settings through the door marked closed.
    """
    known = set(_ALL_FIELDS) | set(_SAVED_ONLY_FIELDS)
    patch = {k: v for k, v in patch.items() if k in known and v not in (None, "")}
    validate(patch)
    if not patch:
        return status()
    data = load()
    data.update(patch)
    _write(data)
    _apply(patch)
    return status()


def clear(*fields: str) -> dict[str, Any]:
    """Forget saved values. The counterpart to :func:`save`, which only ever sets.

    Limited to secrets and saved-only state. Clearing a plain configuration field
    would mean restoring a code default into the live singleton, which ``save``
    has no notion of either — those change by saving a new value, not by clearing.

    An environment variable that was set at process start is left in place: we
    did not put it there, and removing it would misreport what the next request
    actually sends. :func:`status` keeps calling such a value ``env``.

    Gated the same way :func:`save` is, and for the consistency the placement
    argument demands: forgetting the installation's credential is a write, and a
    build that hosts more than one person must not take one from a request. This
    has no route today, but the engine ships a seam for add-on routers — an
    add-on offering "forget my key" would otherwise remove everybody's.
    """
    _refuse_a_hosted_write({f: True for f in fields})
    clearable = {f for f in fields if f in _SECRET_FIELDS or f in _SAVED_ONLY_FIELDS}
    unclearable = set(fields) - clearable
    if unclearable:
        # Refused rather than skipped: a caller that believes it signed a user
        # out must not be told that it worked.
        raise ValueError(
            f"cannot clear {', '.join(sorted(unclearable))}; "
            "only credentials and saved state can be cleared"
        )

    data = load()
    for field in clearable:
        data.pop(field, None)
    _write(data)
    for field in (clearable & set(_SECRET_FIELDS)) - _ENV_AT_START:
        os.environ.pop(_SECRET_FIELDS[field], None)
    return status()


def secret(field: str) -> str | None:
    """The effective value of a managed secret, or ``None``.

    Environment first, then the saved file — the same precedence :func:`_apply`
    enforces, kept in one place. :func:`status` deliberately never returns these;
    this is for the code that has to actually present one.
    """
    if field not in _SECRET_FIELDS:
        raise ValueError(f"{field!r} is not a managed secret")
    return os.environ.get(_SECRET_FIELDS[field]) or load().get(field) or None


# The signing name of `bedrock-runtime`, which is what botocore appends to
# AWS_BEARER_TOKEN_ when it looks for a service-specific credential. It is not
# the client name: the service is `bedrock-runtime` and the signing name is
# `bedrock`. Pinned by a test against botocore's own service model, so a rename
# on their side surfaces here rather than as a lab that silently stops answering.
_BEDROCK_SIGNING_NAME = "bedrock"


def has_credentials(provider: str | None = None) -> bool:
    """Whether ``provider`` (or the current one) has usable credentials.

    anthropic/openai need a single API key in the environment. Bedrock resolves AWS
    credentials through the full boto3 chain (env vars, shared config/SSO, instance
    role), so we ask botocore rather than only checking env vars — otherwise a
    working ``~/.aws`` or instance-role setup would be misreported as "no
    credentials" and wrongly blocked.

    Bedrock accepts **two** credential forms and they resolve on different paths.
    A service-specific credential is a bearer token, which botocore reads at
    client construction from ``AWS_BEARER_TOKEN_<SIGNING_NAME>`` and never through
    the session's SigV4 chain. Asking the chain alone therefore reports a
    correctly configured deployment as having none, and the turn is refused with
    an invitation to open Settings and type a key — on a hosted build, the one
    thing the deployment exists to avoid.
    """
    provider = provider or settings.llm_provider
    if provider == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    if provider == "openai":
        return bool(os.environ.get("OPENAI_API_KEY"))
    if provider == "bedrock":
        try:
            import botocore.session
            import botocore.utils

            # Looked up rather than imported: on a botocore too old to know about
            # bearer tokens, an ImportError here would be caught below and turn a
            # working access key into "no credentials".
            token_from_environment = getattr(botocore.utils, "get_token_from_environment", None)
            if token_from_environment is not None and token_from_environment(_BEDROCK_SIGNING_NAME):
                return True
            return botocore.session.Session().get_credentials() is not None
        except Exception:  # botocore missing or resolution failed -> treat as unset
            return False
    return True  # fake / unknown providers need no credentials


_CREDENTIAL_HINTS: dict[str, str] = {
    "anthropic": (
        "No Anthropic API key is set. Open Settings and add your Anthropic API key to "
        "generate. Browsing and editing the sample catalog works without one."
    ),
    "openai": (
        "No OpenAI API key is set. Open Settings and add your OpenAI API key to "
        "generate. Browsing and editing the sample catalog works without one."
    ),
    "bedrock": (
        "No AWS credentials found for Bedrock. Open Settings to add an AWS access key "
        "and secret, or switch to Anthropic/OpenAI and enter an API key. A deployment "
        "can supply either an access key or a Bedrock bearer token in "
        "AWS_BEARER_TOKEN_BEDROCK instead, so nobody has to enter one here. Browsing "
        "and editing the sample catalog works without one."
    ),
}


def credentials_hint(provider: str | None = None) -> str:
    """An actionable, user-facing message for when ``provider`` has no credentials."""
    provider = provider or settings.llm_provider
    return _CREDENTIAL_HINTS.get(
        provider,
        f"No credentials configured for provider {provider!r}. Open Settings to add them.",
    )
