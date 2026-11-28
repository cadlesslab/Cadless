"""Runtime settings endpoints.

GET /settings returns a masked snapshot (provider, model overrides, and whether
each API key is set — never a key value). POST /settings validates, persists to
``runtime-db/settings.json``, and applies the change without a restart. The
endpoint is unauthenticated, so the tool must bind 127.0.0.1 (see backend.main /
the compose proxy). Delegates all logic to :mod:`cadless.user_settings`.

**A build that hosts more than one person accepts no write here.** That file is
one file for the installation, so a visitor changing a model, a budget or a key
changes it for everybody — and loopback was the only thing standing between this
endpoint and whoever is connected. The refusal lives with the rule it enforces,
in ``user_settings``, so a Python caller inherits it too; the read is deliberately
left alone, because the settings panel renders from it.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from cadless import user_settings

router = APIRouter(prefix="/settings", tags=["settings"])


class SettingsUpdate(BaseModel):
    """Partial settings patch — every field optional; omitted/blank ones are ignored.

    Unknown fields are refused rather than ignored. Operator-only configuration —
    where the execution worker lives, the sandbox's resource limits, the width
    of an embedding — is deliberately absent from this model, and a silent drop
    would leave a caller believing a setting took effect. Refusing says so, and
    keeps the omission from reading as an oversight.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    orchestrator_model: str | None = None
    codegen_model: str | None = None
    aws_region: str | None = None
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None
    # Where the 3D printer lives. Saved state rather than configuration: it is
    # persisted and reported, but never applied to the process or exported, so
    # the address of a device on the operator's network stays out of the
    # environment the code-execution subprocess inherits.
    printer_address: str | None = None
    # What the printer is, as against where it is. Saved state on the same terms
    # as the address above, and typed as numbers so a JSON number arrives as one
    # -- a bed sent as the string "300" would otherwise be stored as text and
    # read back as something `slicing` has to coerce. Ranges live in
    # `user_settings`, which `save()` enforces for Python callers too.
    printer_bed_width: float | None = None
    printer_bed_depth: float | None = None
    printer_max_height: float | None = None
    printer_nozzle_diameter: float | None = None
    printer_filament_diameter: float | None = None
    printer_filament_density: float | None = None
    printer_cartridge_grams: float | None = None
    printer_nozzle_temperature: float | None = None
    printer_bed_temperature: float | None = None
    # The gap left on a printed joint's mating faces. Saved on the same terms as
    # the measurements above -- it belongs to the printer and the material, not
    # to the model -- and typed as a number for the same reason they are.
    printer_joint_clearance: float | None = None
    # Engine tuning knobs, typed rather than str so a JSON number arrives as a
    # number. The default stays None so `exclude_none` can tell "not sent" from
    # "sent as 0/false" — for a knob those are different instructions, where for
    # a string field they never were. Range checks live in `user_settings`,
    # which `save()` enforces for Python callers too.
    rag_top_k: int | None = None
    rag_similarity_floor: float | None = None
    rag_success_weight: float | None = None
    rag_require_tag_overlap: bool | None = None
    bedrock_temperature: float | None = None
    forge_temperature: float | None = None
    vlm_model_slug: str | None = None
    bedrock_model_slug: str | None = None
    bedrock_fast_model_slug: str | None = None
    # Cost-multiplying knobs are declared here on purpose, even though they are
    # refused unless the launch gate is set. Leaving them off the model would
    # make `extra="forbid"` answer 422 — the same reply operator-only fields get
    # — and a caller could not tell "this is never settable" from "switch the
    # gate on". Declared, the refusal comes from `user_settings.validate` with a
    # 400 that names the variable to set.
    vlm_critique_enabled: bool | None = None
    vlm_critique_view_count: int | None = None
    forge_enabled: bool | None = None
    forge_candidate_count: int | None = None
    forge_min_n: int | None = None
    forge_max_n: int | None = None
    repair_max_attempts: int | None = None
    bedrock_max_tokens: int | None = None
    assembly_max_tokens: int | None = None
    edit_max_tokens: int | None = None
    assembly_enabled: bool | None = None


@router.get("")
async def get_settings() -> dict:
    return user_settings.status()


@router.post("")
async def update_settings(body: SettingsUpdate) -> dict:
    try:
        return user_settings.save(body.model_dump(exclude_none=True))
    except ValueError as exc:
        # Unusable provider/model combination (e.g. openai with Claude-slug models).
        raise HTTPException(status_code=400, detail=str(exc)) from exc
