"""Application settings (pydantic-settings, env prefix ``CADLESS_``).

Mirrors the-Engine-v2 config pattern: model selection is by slug,
resolved to a Bedrock ID via :mod:`cadless.model_profiles` at access time so
a bad slug fails fast.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from cadless.model_profiles import resolve_model_id
from cadless.signer_keys import public_key_bytes

#: What kinds of printing a deployment may offer. Defined here rather than in
#: `cadless.printing`, which re-exports them: the validator below needs them and
#: the import runs the other way.
PRINTING_MODES = ("auto", "download", "off")

#: What a start does about files nothing refers to.
#:
#: There is no value here that deletes. The rule that decides what an orphan is
#: has never run outside a test, and it is a rule whose mistakes are not
#: recoverable, so it reports for a while first. Adding `delete` is a separate
#: decision, taken on what these reports turn out to say.
SWEEP_MODES = ("report", "off")


class Settings(BaseSettings):
    # Input is left out of a refusal: what the operator wrote is repeated, in
    # part, into the log of a start that failed, and a private key pasted where
    # a trusted signer's public one goes would be.
    model_config = SettingsConfigDict(
        env_prefix="CADLESS_", env_file=".env", extra="ignore", hide_input_in_errors=True
    )

    # Storage — DB + artifact blobs live under data_dir.
    data_dir: Path = Path("runtime-db")

    # What a start does about artifact files nothing refers to. Operator-only:
    # it is in none of the settings endpoint's field maps, so no request reaches
    # it. `report` measures and logs; `off` does not look.
    sweep_on_start: str = "report"

    # Read as absolute paths, so every file the server names under them is named
    # by where it is: a failure a person reads is cut of each absolute path in
    # it, and a path given relative to where the server runs would be told whole.
    @field_validator("data_dir", "worker_staging_dir")
    @classmethod
    def _absolute(cls, value: Path | None) -> Path | None:
        return None if value is None else value.absolute()

    @field_validator("sweep_on_start")
    @classmethod
    def _known_sweep_mode(cls, value: str) -> str:
        """Refuse a value this does not understand, at startup.

        `Settings` is built at import, so this stops the process rather than
        surfacing on a request. Reading an unknown value as "on" would be the
        worse mistake in the other direction too: whichever way it guessed, the
        operator would believe something that is not so about a pass that walks
        their whole artifact tree.
        """
        cleaned = (value or "").strip().lower()
        if not cleaned:
            return SWEEP_MODES[0]  # unset, which a compose file spells `${VAR:-}`
        if cleaned not in SWEEP_MODES:
            raise ValueError(
                f"CADLESS_SWEEP_ON_START={value!r} is not one of {', '.join(SWEEP_MODES)}."
            )
        return cleaned

    @property
    def db_path(self) -> Path:
        # One-time migration from the pre-rename product name: adopt an
        # existing vulcan.db so upgraded deployments keep their data. Never
        # overwrites a cadless.db that already exists.
        new = self.data_dir / "cadless.db"
        legacy = self.data_dir / "vulcan.db"
        if legacy.exists() and not new.exists():
            try:
                legacy.rename(new)
            except FileNotFoundError:
                pass  # a concurrently starting process won the rename
        return new

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    # Catalog content (house + mechanical catalogs, eval prompts) lives OUTSIDE the
    # repo so it survives Docker image rebuilds via a bind mount, and is
    # the location the authoring pipeline writes generated parts/houses into.
    # Override with CADLESS_CATALOG_ROOT; in docker it is bind-mounted to the same
    # path so the default resolves identically on host and in the container.
    catalog_root: Path = Path("./catalog")

    def domain_catalog_dir(self, domain: str) -> Path:
        """Content root for a registered catalog domain (#46).

        Registry-driven: the domain's entry declares its dirname under
        ``catalog_root``, so adding a domain never touches this module.
        Raises ``ValueError`` for unregistered domains.
        """
        # Imported lazily so config stays import-light and cycle-free.
        from cadless.catalog.domains import get_domain

        return self.catalog_root / get_domain(domain).content_dir

    @property
    def house_catalog_dir(self) -> Path:
        return self.domain_catalog_dir("house")

    @property
    def mech_catalog_dir(self) -> Path:
        return self.domain_catalog_dir("mechanical")

    # Whether this build is hosting more than one person, and therefore must not
    # start without something able to say who is asking.
    #
    # Off is the local tool: no resolver, one implicit user, nothing to
    # configure. On is a deployment declaring that identity is not optional, and
    # it makes a missing or broken resolver a refusal to boot rather than a
    # silent fall back to that one implicit user — which would leave everyone
    # reading everyone else's work while the app answered normally.
    #
    # It is a launch decision rather than a runtime one, and deliberately not
    # settable through the settings endpoint: an unauthenticated caller must not
    # be able to switch identity off.
    require_identity: bool = False

    # CORS — comma-separated origins via CADLESS_CORS_ALLOW_ORIGINS.
    cors_allow_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    # Mount prefix behind the platform Caddy (e.g. /apps/cadless/api). Only affects
    # OpenAPI/docs link generation; the bundled Caddy strips the prefix before
    # requests reach the app. Empty for bare local dev.
    root_path: str = ""

    # Pluggable LLM seam — provider selection + per-role model slugs.
    # `llm_provider` picks the ChatProvider built by cadless.llm.registry;
    # the role slugs resolve through model_profiles like the bedrock slugs below.
    llm_provider: str = "anthropic"  # bedrock | anthropic | openai | fake
    orchestrator_model: str = (
        "opus-4-6"  # Opus-tier planning/orchestration (override via CADLESS_ORCHESTRATOR_MODEL)
    )
    codegen_model: str = "sonnet-4-6"  # build123d code generation

    # Embeddings — vendor-neutral embed() seam. Default backend is
    # Bedrock Titan Text Embeddings V2, reusing the Bedrock region/creds below.
    # The model id is surfaced here so the backend is swappable. Titan V2 supports
    # 256/512/1024 output dimensions; 1024 is the model default.
    embed_model_id: str = "amazon.titan-embed-text-v2:0"
    embed_dimensions: int = 1024
    # OpenAI embeddings backend: used when llm_provider=openai. The text-embedding-3
    # family accepts a dimensions override, so embed_dimensions above applies to it
    # too (keeps the KB vector store dimension-stable). Anthropic has no embeddings
    # API — RAG/KB embed calls skip cleanly there.
    openai_embed_model: str = "text-embedding-3-small"

    # Dynamic RAG retrieval into the codegen prompt. At generation we
    # embed the request the same way B3 embedded entries, retrieve top-k known-good
    # KB entries (cosine similarity + feature-tag filter) behind a similarity floor,
    # and inject them as grounding. Purely additive: an empty KB (or all candidates
    # below the floor) degrades to the no-retrieval prompt.
    rag_top_k: int = 3  # how many grounding examples to inject
    rag_similarity_floor: float = 0.55  # min cosine sim for a candidate to qualify
    rag_success_weight: float = 0.2  # blend weight for the provenance success signal
    rag_require_tag_overlap: bool = False  # require >=1 feature-tag overlap to retain

    # Transcript compaction / session hygiene. Long chat sessions grow
    # the neutral `history` replayed into each turn unboundedly; once it exceeds the
    # threshold we fold the OLDER turns into a single rolling synopsis and keep only
    # the most recent N messages verbatim, so agent context stays bounded regardless
    # of session length. The durable code source of truth stays the script_versions
    # chain — compaction only rewrites the conversational transcript fed to the model.
    # Purely additive: a session at/below the threshold replays today's full history.
    transcript_compact_threshold: int = 40  # message count above which to compact
    transcript_keep_recent: int = 12  # most-recent messages kept verbatim

    # AWS / Bedrock
    aws_region: str = "us-east-1"
    bedrock_model_slug: str = "sonnet-4-6"  # primary codegen
    bedrock_fast_model_slug: str = "haiku-4-5"  # cheap checks / fast path
    bedrock_max_tokens: int = 2000
    bedrock_temperature: float = 0.0
    bedrock_max_retries: int = 4

    # Execution worker limits
    exec_timeout_secs: float = 30.0  # wall-clock; also drives the child CPU rlimit
    # The same clock for a build on a turn that asked for an assembly. Its order
    # search gets a share of what the build leaves of the clock, and a split of
    # many parts with running fits needs more than the plain clock leaves it;
    # refused for running out of time, a sound split reads as one that could not
    # be checked. Every other build keeps the plain clock, measured or not.
    assembly_exec_timeout_secs: float = 90.0
    # The clock for running step code again that already built where it was
    # written (#34): offline catalog baking and authoring, and the rebuild of a
    # received package's steps on import. Re-authored house steps run 20-200s+
    # of pure OCCT booleans (cumulative boolean ladders); the 30s limit above is
    # tuned for *live user codegen* and must not gate runs over such step code,
    # which take far longer.
    bake_exec_timeout_secs: float = 300.0
    # Seconds one import may spend rebuilding a format-2 kit a leaf at a time,
    # each leaf on the clock above: the most of the build worker one import
    # takes, a hostile kit's included, since one kit is rebuilt at a time. Six
    # hours where nothing is set, several times what a kit of about three
    # hundred recipes takes from an empty store on a worker of two processors
    # (RUNBOOK.md has what was measured): lower, such a kit is refused on its
    # first import, though sending it again goes on; higher, one sender holds
    # a worker's turns for longer. Zero
    # rebuilds no kit a leaf at a time: a kit is then built as its one script,
    # on the clock above within an import's budget for its steps, which
    # refuses a kit of a few hundred solids. Operator-only, like the worker's
    # address: it is in none of the settings endpoint's field maps.
    import_kit_budget_secs: float = Field(default=6 * 3600.0, ge=0)

    # Remote execution worker. When set, the api delegates code execution to the
    # isolated worker service instead of spawning a local subprocess: an http://
    # address over a network, or unix:<path> over that socket. Empty = run locally.
    worker_url: str = ""
    # How many builds may be with that worker at once; 0 for no cap. One by
    # default, because a worker runs one build at a time: a second sent
    # meanwhile is answered as busy and sent again, so past the number of
    # workers behind an http address a higher cap only moves the queue there; a
    # unix: address is held to one whatever this says. A build waits for a slot
    # and for a busy worker together at most for its own clock, and as long
    # again as an imported kit's leaf ahead of it may hold the slot; one that
    # gets neither in time never starts. Held per process. Operator-only, like
    # the worker's address: it is in none of the settings endpoint's field maps.
    worker_max_builds: int = 1
    # Where a delegated build writes its files. For each build the api makes a
    # directory of its own here, sends it to the worker, and once the worker has
    # answered copies the build's files out of it once, into the run directory it
    # keeps under the data directory, and removes it; from a build that failed
    # it copies nothing but a closure's leaves. The worker is given this
    # and nothing else of storage, so what it runs cannot reach the database, the
    # stored artifacts or the settings. The api and the worker name the same
    # directory. Unset, it sits under the data directory.
    worker_staging_dir: Path | None = None
    # The largest file a build may write. Each process holds the children it runs
    # to it while they write, one byte past it being where a write fails, and
    # the api takes no larger file out of staging. A build that writes a larger
    # one under a name a build writes is refused rather than cut short.
    worker_file_max_bytes: int = 256 * 1024 * 1024
    # The most one build's files may hold, all together: held while the child
    # writes them, by each process for the children it runs, and again when the
    # api takes them out of staging. Each file taken is kept, and a build can
    # name as many parts as it likes, so without a bound one build could fill
    # the data directory.
    worker_run_max_bytes: int = 1024 * 1024 * 1024

    # The most solid bytes one measurement may send the worker. It bounds the
    # bytes a request holds while it is read, many times over as base64 and
    # parsed, not what decoding and measuring them take: that goes by the
    # solids' faces as much as by their bytes, so a valid solid under the cap
    # can still need more than the memory below, and its measurement then ends
    # for memory.
    worker_measure_max_bytes: int = 16 * 1024 * 1024
    # The memory a measurement may take past what the kernel it loads holds
    # already, and the measuring process is held to it: bytes that ask the
    # kernel for more -- a count inside a solid's bytes, which no check can see
    # past -- end that process rather than the worker. Writing a mesh is what
    # costs most, and that goes by the solid's surface, not its bytes: a solid
    # whose mesh needs more than this is not written here.
    worker_measure_memory_bytes: int = 512 * 1024 * 1024
    # The most solid bytes the request for a kit's whole STEP may send the
    # worker: the kit's distinct solids, as the store keeps them, sent once
    # each. A cap of its own, since the whole of a kit of hundreds of solids
    # holds more than one measurement carries; the api holds a request of this
    # many bytes, a third larger as base64 and again as it is written, and the
    # worker as much while it reads one, so it is what one kit's import may
    # take of each for the moment it is sent. A kit past it keeps no whole
    # STEP, and its import says so. A default of its own, 16 MiB, the number
    # a measurement's cap has and no setting that follows it: changing the
    # measurement's leaves this where it is. It is about what the whole's
    # memory below writes a file of: raised alone, a kit past that memory is
    # sent all the same, for a file it does not get. Set on the api and the
    # worker alike.
    worker_whole_max_bytes: int = Field(16 * 1024 * 1024, gt=0)
    # The memory the process that writes a kit's whole STEP may take past the
    # kernel it loads, and that process is held to it. A setting of its own,
    # with a default of its own, 512 MiB: the number a measurement's memory
    # has, which it does not follow where that one is changed. So hosting one
    # large kit does not give every measurement the worker makes a larger
    # budget. The
    # worker starts that process only where its memory cap has room for this,
    # the process's kernel, the solids sent, the largest file a build may
    # write and a holder, and it runs no other job beside it. Only the worker
    # reads it.
    worker_whole_memory_bytes: int = Field(512 * 1024 * 1024, gt=0)
    # The most parts of a kit rebuilt a leaf at a time whose whole STEP is
    # written from its stored solids. The file grows with the distinct solids,
    # not the parts, each of which adds a placement, so the default is every
    # part a kit may place; lower, a kit of more parts keeps no whole STEP and
    # its import says so, and at zero none is written for any kit past the
    # parts one process measures. Operator-only.
    import_kit_whole_max_parts: int = Field(default=2000, ge=0)
    # The private data one leaf of a closure may map past the kernel it loads,
    # on Linux: past it the leaf's own allocations fail. The same whether the
    # leaf is built alone or beside others, so how many share the worker never
    # changes the solid a recipe builds. Memory a leaf shares is outside it,
    # held by the cgroup alone. The worker builds leaves side by side on Linux,
    # no more at once than its cgroup (version 2) has processors, room under
    # its cap on processes, and memory for slots of a leaf's kernel, this, two
    # of the largest file a build may write and a holder -- the host's
    # available memory where no cgroup above it has a cap -- and only where the
    # kernel refuses one process tracing another of its user. Else, and where
    # the memory cannot be read, one at a time.
    worker_leaf_memory_bytes: int = Field(1024 * 1024 * 1024, gt=0)
    # The most records and bytes the store of pair facts under data_dir keeps
    # before it stops writing. Each fact is a few hundred bytes; a level's
    # record, which may run to a megabyte, takes from the share of the bytes
    # the facts leave.
    facts_most_records: int = 200_000
    facts_most_bytes: int = 512 * 1024 * 1024

    # The least time a stored node no one holds is kept after it was last
    # stored, found or read, and how old what a cut-short put or retirement left
    # must be before it is removed. It covers a put between recording a node and
    # holding it, so it is a minute at the least; the API collects this often.
    solid_store_grace_secs: float = Field(3600.0, ge=60.0)
    # The most bytes the stored solids no one holds may take, those within the
    # grace period among them, before the least recently used past it go: a
    # later build or closure that makes one of them again finds it rather than
    # building and measuring it. Held solids count for nothing here. 0 keeps
    # none past the grace period.
    solid_store_unheld_max_bytes: int = Field(1024 * 1024 * 1024, ge=0)

    # Who may sign a catalog package so that importing it keeps its part files
    # as signed instead of rebuilding them: a signer's name to the base64 of its
    # raw 32-byte Ed25519 public key, read from CADLESS_TRUSTED_SIGNERS as a
    # JSON object. Operator-only: it is in none of the settings endpoint's field
    # maps, since a request that could name a signer could vouch for its own
    # package. Removing a signer here does not touch what was already accepted
    # on its signature.
    trusted_signers: dict[str, str] = {}

    @field_validator("trusted_signers")
    @classmethod
    def _signer_keys(cls, value: dict[str, str]) -> dict[str, str]:
        """Refuse, at startup, a signer whose key could never verify a signature
        or would verify a forged one, and one key under two names.

        Left to the first import, a mistyped key would read as every package from
        that signer failing its signature. One key under two names would let a
        package name either signer, so which one vouched for it would mean
        nothing.
        """
        named: dict[bytes, str] = {}
        for name, key in value.items():
            try:
                raw = public_key_bytes(key)
            except ValueError as exc:
                raise ValueError(
                    f"CADLESS_TRUSTED_SIGNERS gives {name!r} a key that {exc}; each key is "
                    "the base64 of a raw Ed25519 public key of 32 bytes."
                ) from None
            if raw in named:
                raise ValueError(
                    f"CADLESS_TRUSTED_SIGNERS gives {named[raw]!r} and {name!r} the same key."
                )
            named[raw] = name
        return value

    @property
    def worker_staging_root(self) -> Path:
        return self.worker_staging_dir or self.data_dir / "worker-staging"

    # What kind of printing this deployment offers. Operator-only: it is in none
    # of the settings endpoint's field maps, so a request cannot reach it.
    #   auto     - send when a printer address is configured, download otherwise
    #   download - never send, whatever is configured
    #   off      - neither
    # `auto` is the honest default because the question a deployment is really
    # answering is whether it can reach the device, and a configured address is
    # that question asked directly. A build that cannot save one -- anything
    # refusing settings writes -- lands on download without being told to.
    printing: str = "auto"
    # The largest G-code file the slicer may write, held while it writes it.
    # Its own cap rather than the worker's per-file one, so the two are tuned
    # apart: that one is sized for a build's meshes and solids.
    slicer_max_bytes: int = Field(256 * 1024 * 1024, ge=1)

    @field_validator("printing")
    @classmethod
    def _known_printing_mode(cls, value: str) -> str:
        """Refuse a value this does not understand, at startup.

        Falling back to a default would be the wrong kindness here. This is the
        switch an operator reaches for to stop a deployment opening connections,
        and `false`, `0`, `no` and `disabled` are what they are most likely to
        write to mean exactly that. Every one of them is "not a mode I know", so
        a tolerant reading turns the switch on. `user_settings._env_flag` states
        the rule this follows: a boundary that opens when someone writes
        `=false` is worse than no boundary, because it is believed to be closed.

        Raising is safe because this runs while `Settings` is being built, which
        is at import -- a bad value stops the process starting rather than
        surfacing on a request, and `backend/app.py` already refuses to start
        on a security gate it cannot honour.
        """
        cleaned = (value or "").strip().lower()
        if not cleaned:
            # Genuinely unset, which a compose file spells `${CADLESS_PRINTING:-}`.
            # Different from `false`: nobody writes an empty string to mean off.
            return PRINTING_MODES[0]
        if cleaned not in PRINTING_MODES:
            raise ValueError(
                f"CADLESS_PRINTING={value!r} is not one of {', '.join(PRINTING_MODES)}. "
                "To switch printing off, write `off`."
            )
        return cleaned

    # Repair loop
    repair_max_attempts: int = 3

    # Forge mode best-of-N fan-out (C1). For a flagged fresh generation
    # we fan out N independent generate runs IN PARALLEL at a higher temperature
    # for diversity, then (C2) judge/select among them. C1 ships only the parallel
    # primitive + this temperature plumbing; the on/off toggle and live wiring are
    # gated behind C4, so these defaults are inert until then.
    forge_candidate_count: int = 3  # N candidates to fan out when forge is on
    forge_temperature: float = 0.8  # higher temp for candidate diversity

    # Forge mode toggle + budget-scaling (C4). Forge is default-OFF and
    # opt-in: a turn must opt in (the per-turn `forge` flag on the chat request) AND
    # `forge_enabled` must be on for the race to run (both-true gate). This global
    # switch is the kill-switch — flipping it off disables forge for every turn
    # regardless of opt-in, so the expensive N×tokens + N×OCCT path is never on by
    # accident.
    forge_enabled: bool = False  # global kill-switch; both-true gate with per-turn opt-in
    # N is BUDGET-SCALED, not a hard constant: N = clamp(forge_budget //
    # forge_candidate_cost, forge_min_n, forge_max_n). Budget/cost are in the same
    # abstract unit (a relative "spend"); their ratio is how many candidates the
    # budget buys, then clamped to a sane window. Defaults buy a 3-way race.
    forge_budget: int = 6  # total spend allotted to one forge turn
    forge_candidate_cost: int = 2  # spend per candidate (tokens+OCCT, abstract unit)
    forge_min_n: int = 2  # floor: a race needs >=2 samples to be a race
    forge_max_n: int = 5  # ceiling: cap the cost blast-radius of one turn

    # The bed-split brief. Default-OFF and opt-in on the same both-true terms as
    # forge: a turn passes the per-turn `assembly` flag AND this switch must be
    # on. What it gates is not cost but reliability -- the brief asks the model
    # to split a part too large for the bed into interlocking pieces, which is the
    # hardest thing in the prompt for it to get right. It selects the brief and
    # the checks an assembly turn is held to; every build of several parts is
    # measured whatever it says.
    assembly_enabled: bool = False
    # The codegen output cap for generation on an assembly turn, and the least a
    # refine or repair on one asks for, in place of bedrock_max_tokens. The brief asks for interlocking joints and clearances
    # on every seam, and the script that answers it does not fit the plain cap.
    # Raised here rather than for every call, because a plain part's script fits
    # the smaller cap and a cap is what stops a runaway reply.
    assembly_max_tokens: int = 6000
    # How far a refine or repair call may raise its cap. Such a call hands back
    # the whole script it was shown, so it sizes its cap from that script and
    # stops raising here. It never asks for less than generation would, so a
    # ceiling set below that changes nothing, and a short script asks for
    # exactly what generation asks for.
    edit_max_tokens: int = 16000
    # Refine and repair ask for search-and-replace blocks, or the whole script
    # where most of it changes. Off until repeated eval runs show an edit made
    # this way keeps the quality a whole-script edit has.
    edit_patches_enabled: bool = False

    def forge_scaled_n(self) -> int:
        """Budget-scaled candidate count for an active forge turn (pure helper).

        ``N = clamp(forge_budget // forge_candidate_cost, forge_min_n, forge_max_n)``.
        The budget divided by the per-candidate cost is how many candidates the
        spend buys; clamping keeps N within ``[forge_min_n, forge_max_n]`` so a huge
        budget can't blow up cost and a tiny one still races. A non-positive cost
        degrades to ``forge_max_n`` rather than dividing by zero. Deterministic and
        side-effect free so it is trivially unit-testable.
        """
        raw = (
            self.forge_max_n
            if self.forge_candidate_cost <= 0
            else (self.forge_budget // self.forge_candidate_cost)
        )
        return max(self.forge_min_n, min(self.forge_max_n, raw))

    # Conversational agent loop — hard caps that bound one user turn so
    # a misbehaving model can never run the tool loop unboundedly.
    # The node tools, by which the model writes a nested project one leaf or
    # placement at a time. Off until they have been tried on real turns; off, chat
    # offers the tools and context it did before them.
    agent_node_tools: bool = False
    agent_max_tool_iters: int = 6  # max tool round-trips per user turn
    agent_token_budget: int = 200_000  # cumulative tokens/turn before forced stop
    agent_time_budget_secs: float = 120.0  # wall-clock/turn before forced stop
    # An assembly turn's builds write a multi-part script, run the repair loop on
    # it and then measure every part, so the plain budget leaves no room to retry
    # a refused build. Used in place of agent_time_budget_secs when the turn
    # carries an assembly spec, asked for or inherited.
    assembly_agent_time_budget_secs: float = 300.0
    # How long a stopping server gives its running chat turns to finish, and then
    # gives the ones it cuts short to record that they were interrupted. Short,
    # because a container is commonly killed ten seconds after it is asked to stop
    # (Docker's default) and both waits are meant to fit inside that; a turn the
    # kill cuts off is left for the next start to settle.
    chat_shutdown_grace_secs: float = 4.0
    # Whether startup settles chat replies an earlier process left pending, as
    # interrupted. Turns live in the process that ran them, so a reply older than
    # this process can have nothing running in it -- true only while one process
    # writes to the store, since another live process's reply is just as old. Turn
    # it off where more than one process writes the store.
    settle_interrupted_on_start: bool = True
    # Per-CALL output cap for the orchestrator. Distinct from the codegen
    # bedrock_max_tokens (2000, fine for short build123d scripts; an assembly
    # turn takes assembly_max_tokens, and an edit of a long script up to
    # edit_max_tokens): an orchestrator
    # turn streams extended thinking PLUS text PLUS a tool call, and 2000 truncates
    # that — a cut-off tool call arrives with empty input and stop_reason=max_tokens,
    # so the action silently never runs. Give the agent ample headroom.
    agent_max_tokens: int = 8192
    # Convergence/cycle awareness: after this many failed build tool
    # calls at the SAME repair stage within one turn, the agent appends guidance
    # steering the model to ask_clarification instead of burning more budget on the
    # same failure. Layered above the identical-tool-call debounce.
    agent_same_stage_escalation: int = 2

    # Reference images attached to a chat turn. Enforced at the request boundary
    # so an attachment that cannot work is refused before a turn starts — once the
    # turn is running, an error aborts it and reverts the project's version, which
    # is a destructive way to say "that file was too big".
    #
    # The per-image ceiling is the tightest of the vendors we translate to, not the
    # most generous: Bedrock Converse caps an image at 3.75 MB, while Anthropic
    # allows 5 MB and OpenAI more still. Accepting a 5 MB image would mean taking a
    # file that fails for whoever is on Bedrock.
    chat_image_max_bytes: int = 3_750_000  # per image, decoded
    chat_image_max_turn_bytes: int = 7_500_000  # all images in one turn, decoded
    chat_image_max_count: int = 4  # per turn
    # The intersection of what the four adapters can encode. A format outside this
    # list is refused by name rather than guessed at.
    chat_image_media_types: list[str] = [
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
    ]

    # The VLM render-critique repair signal — ON. A turn that builds a valid
    # solid of the wrong shape is the failure this catches and nothing else
    # does, so it is worth the extra vision round-trip it costs per round. On
    # its own it still does nothing: a pipeline built with no critic never
    # critiques whatever this says.
    vlm_critique_enabled: bool = True
    # How many of the renderer's views one critique carries. Every view is
    # another image on every turn, which is why the count is a setting rather
    # than a constant — and why raising it is gated like the other knobs that
    # multiply per-turn spend.
    vlm_critique_view_count: int = 4
    # How large each of those views is drawn, in pixels a side. At the thumbnail
    # size a small edge treatment reads as a square corner, and a reviewer asked
    # about every feature the request names then calls a correct part wrong.
    # Every step up multiplies the image tokens each critique sends, which is
    # why the size is a setting rather than the renderer's default. Bounded so a
    # mistyped size fails when the settings load rather than on every critique.
    vlm_critique_view_size: int = Field(768, ge=64, le=2048)
    vlm_model_slug: str = "sonnet-4-6"  # vision-capable

    @property
    def vlm_model_id(self) -> str:
        return resolve_model_id(self.vlm_model_slug)

    # Tessellation
    gltf_deflection: float = 0.1

    @property
    def bedrock_model_id(self) -> str:
        return resolve_model_id(self.bedrock_model_slug)

    @property
    def bedrock_fast_model_id(self) -> str:
        return resolve_model_id(self.bedrock_fast_model_slug)


def file_size_limit(cap: int) -> int:
    """The file-size limit a child held to ``cap`` runs under: one byte past it,
    so that a file cut at the limit is told from one that fits the cap exactly."""
    return cap + 1


def refuse_file_caps_past_the_limit(cfg: Settings, *names: str) -> None:
    """Raise :class:`ValueError` naming every file cap in ``names`` this process
    could not hold a child to.

    A child is held to :func:`file_size_limit` of such a cap as its hard limit,
    and no process raises a hard limit past its own: under a lower one, setting
    it fails, and with it every slice or build, each saying only that the
    limits could not be set. Not a validator of :class:`Settings`: a child held
    to such a limit builds them too, and would refuse what its parent applied.
    Where there is no such limit, or no resource module to read it, there is
    nothing to hold a cap to.
    """
    try:
        import resource
    except ImportError:
        return
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    if hard == resource.RLIM_INFINITY:
        return
    past = [
        f"CADLESS_{name.upper()}={getattr(cfg, name)}"
        for name in names
        if file_size_limit(getattr(cfg, name)) > hard
    ]
    if past:
        raise ValueError(
            f"{', '.join(past)} cannot be held: a child is held to one byte past its cap, "
            f"and this process may write no file past {hard} bytes. Set each to at most "
            f"{hard - 1}, or raise the host's file-size limit."
        )


settings = Settings()
