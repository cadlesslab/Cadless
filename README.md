# Cadless

Describe a part in plain language, get real engineering CAD back — an exact
B-Rep solid you can export to STEP for manufacturing or STL for your 3D printer.

An LLM translates your description into [build123d](https://github.com/gumyr/build123d)
parametric Python. The code is statically validated, executed in an isolated
worker, and rendered in your browser. When it fails, the error goes back to the
model and it tries again.

```
"a mounting bracket, 60 mm wide, with two M4 holes 40 mm apart"
        ↓  LLM  →  build123d code
        ↓  static validation  →  sandboxed execution
        ↓  B-Rep solid
   STEP · STL · OBJ · GLB
```

The result is **parametric**, not a frozen mesh: every part keeps the code that
built it, so you can change a dimension and rebuild instead of starting over.

Ask for a design as several interlocking parts and Cadless checks that they go
together — each inside the printer's build volume, no two sharing space — and
measures an order in which they come apart. The viewport plays that order a
step at a time, apart and back together; a catalog kit can carry a motion of its
own, in which several parts can leave together and a sub-assembly comes off
whole before it comes apart. Below, two designs from the bundled
catalog rebuilt as assemblies: a piston assembly and a butt hinge.

<p align="center">
  <img src="docs/media/assembly-piston.gif" width="400" alt="Piston assembly in the viewport: the wrist pin slides out sideways, the piston lifts off the connecting rod, and both go back">
  <img src="docs/media/assembly-hinge.gif" width="400" alt="Butt hinge in the viewport: the pin lifts out of the knuckles, one leaf slides away, and both go back">
</p>

Every model of several parts the generator builds is checked for parts that
share space. Asking for a part split to fit your printer's bed — held to the
bed, to joints that mate, to an order the pieces go together in, and to the
overall size you asked for — is off by default and needs a model key: set
`CADLESS_ASSEMBLY_ENABLED=true`, then switch on **Assembly** in the chat
composer for the turn.

---

## Quick start

```bash
git clone https://github.com/cadlesslab/Cadless.git
cd Cadless
docker compose up --build
```

Open **http://localhost:8800**.

### It works before you add an API key

| Without a key | With a key |
|---|---|
| Browse the bundled catalog | Generate new parts from a description |
| **Change parameters and rebuild** | Automatic repair loop when code fails |
| Export STEP / STL / OBJ / GLB | Re-author existing catalog items |
| Inspect the code behind every part | |

The bundle ships 39 parametric items to start from, across four domains:
mechanical parts (brackets, fasteners, an engine set), furniture, enclosures and
fixtures, and one reference house (provenance in [CREDITS.md](./CREDITS.md)).
Most are built as a ladder of steps, so you can read how a part was arrived at
and not just its final shape. Rebuilding one is the fastest way to see what this
tool actually does — edit a dimension, watch the solid change. No account, no
key, no signup.

### Adding a key

Open **Settings** in the app and pick a provider:

| Provider | Credential |
|---|---|
| Anthropic | `sk-ant-…` API key |
| OpenAI | `sk-…` API key |
| AWS Bedrock | AWS credentials (or an instance role) |

Settings are saved locally under the app's data volume and take effect
immediately — no restart. You can also set them as environment variables (see
`.env.example`); environment variables win when both are present.

Generation quality differs by provider — build123d is less represented in
pretraining than some CAD languages, so results vary. Measured pass rates per
provider are published with each backend release.

**Current measurement** — 12-prompt mechanical benchmark, temperature 0, two
runs (results identical across runs):

| Provider · model | Success | First try | Notes |
|---|---|---|---|
| AWS Bedrock · claude-sonnet-4-6 | **12/12** | 12/12 | |
| Anthropic · claude-sonnet-4-6 | **12/12** | 12/12 | |
| OpenAI · gpt-4o | **11/12** | 10/12 | one part auto-repaired; one (`Wedge`) consistently misuses the build123d API |

Small benchmark, honest numbers: it covers common mechanical primitives, not
everything you will ask for.

---

## ⚠️ Read this before you expose it

This tool **executes code that an LLM wrote**. That is the whole point, and it
is also the risk.

Generated code is defended in three layers:

1. **Static validation** — an AST pass runs before anything executes, in the
   execution child itself. Only `build123d`, `math` and `copy` may be imported;
   `eval`, `exec`, `open`, `__import__`, `getattr` and friends are rejected, as
   are `__dunder__` names, private attributes, the interpreter's frame and
   code attributes, and setting any attribute but a part's name, colour and
   placement. The script then runs with an allow-list of builtins and sees
   only the reviewed public names of those three modules.
2. **Process isolation** — execution happens in a fresh subprocess with CPU,
   memory and wall-clock limits.
3. **Container** — network and filesystem isolation.

**There is no fourth layer.** Containers share the host kernel, so this stack is
not hardened against deliberately hostile code — no gVisor, no microVM. That is
an acceptable trade for a tool you run locally on your own machine with your own
prompts, and it is *not* acceptable for a shared or internet-facing deployment.

Two consequences:

- **Keep it on `localhost`.** The settings endpoint stores API keys and has no
  authentication. Do not bind it to `0.0.0.0`.
- **Catalog items contain executable code.** If you import one from someone
  else, it runs on your machine. It passes the same validation gate as generated
  code, but treat third-party items with the caution you'd give any script.

---

## What a catalog item is

Each item keeps the whole chain from intent to geometry:

```
<item>/
  manifest.json          name, tags, geometry summary, provenance
  steps/NN.py            the build123d code (this is the part that matters)
  artifacts/NN/model.*   baked STEP / GLB / STL / OBJ
  artifacts/thumbnail.png
```

Because the code travels with the geometry, an item is something you can *edit*,
not just something you can view. Rebuilding is deterministic and needs no API
key.

---

## Configuration

Every variable is optional. See `.env.example` for the full list.

> Upgrading from a pre-rename checkout: environment variables moved from the
> `VULCAN_` prefix to `CADLESS_` (same names otherwise), and the runtime
> database file is adopted under its new name automatically on first start.

| Variable | Default | Purpose |
|---|---|---|
| `CADLESS_LLM_PROVIDER` | `anthropic` | `anthropic` \| `openai` \| `bedrock` |
| `ANTHROPIC_API_KEY` | — | Anthropic credential |
| `OPENAI_API_KEY` | — | OpenAI credential |
| `AWS_REGION` | — | Bedrock region (AWS creds resolve normally) |
| `CADLESS_CATALOG_ROOT` | `./catalog` | Where catalog items live |
| `CADLESS_DATA_DIR` | `/data` | Database and saved settings |
| `CADLESS_EXEC_TIMEOUT_SECS` | `30` | Per-execution wall-clock limit |
| `CADLESS_ASSEMBLY_EXEC_TIMEOUT_SECS` | `90` | The same limit for a build on a turn that asked for an assembly, whose order search needs the time |
| `CADLESS_WORKER_MAX_BUILDS` | `1` | How many builds each API process hands the execution worker at once (`0`: no cap; a `unix:` worker address is held to one whatever this says). The rest wait for a slot, at most their own wall-clock limit. A worker runs one build at a time; a build it answers as busy is sent again within the same wait |
| `CADLESS_WORKER_STAGING_DIR` | `/staging` | Where the worker writes a build's files, and the only storage it mounts; the API copies them out of it once. API and worker name the same directory. Unset, it sits under the data directory, which a worker mounting that directory reaches whole |
| `CADLESS_WORKER_FILE_MAX_BYTES` | `268435456` | The largest file a build may write, held while it is written and again when the API takes it out of staging; a build that writes a larger one fails. Each process holds the builds it runs to its own setting. Kept below the host's file-size limit, or the start is refused |
| `CADLESS_WORKER_RUN_MAX_BYTES` | `1073741824` | The most one build's files may hold together, held while they are written and again when the API takes them out of staging; a build whose files pass it fails. Each process holds the builds it runs to its own setting |
| `CADLESS_WORKER_MEASURE_MEMORY_BYTES` | `536870912` | The memory the worker lets one measurement of a stored model, or the putting together of a closure of items, take past what the kernel holds once loaded, its threads as many as the processors the worker is given; the measuring process ends past it, and the measurement fails |
| `CADLESS_WORKER_LEAF_MEMORY_BYTES` | `1073741824` | The private data one leaf of a closure of items may map on Linux past what its geometry kernel holds once loaded; past it the leaf's own allocations fail. The same whether the leaf is built alone or beside others, so how many share the worker never changes what a recipe builds. The worker builds a closure's leaves side by side on Linux, no more at once than it has processors, than its cgroup (version 2), and any cgroup above it, has room for leaves of this size with their kernel, two of their largest file and a holder, nor than its cap on processes holds, and only where the kernel refuses one process tracing another of its user (Yama `ptrace_scope` 1 or more); where no cgroup has a memory cap, the host's available memory is the room. Memory a leaf shares (a shared mapping, a memory file, `/tmp`) is outside its budget: a hostile leaf built beside others can take the container past its memory cap, which then ends a sibling or the worker (which restarts); only the cgroup bounds it. The bundled compose stack (1024m) builds one leaf at a time |
| `CADLESS_WORKER_MEASURE_MAX_BYTES` | `16777216` | The most solid bytes one measurement of a stored model, or one closure of items, may send the worker, and the most the leaves the worker builds for a closure may add to it; the solid store keeps no solid larger, as it could not be measured again; the API refuses more, or a request larger than the worker reads, before sending, and the worker refuses a larger request having read no more than the cap's base64 and a margin of a kilobyte for each part a build may have. Set it the same for both |
| `CADLESS_WORKER_WHOLE_MAX_BYTES` | `16777216` | The most solid bytes the request for an imported kit's whole STEP may send the worker: the kit's distinct solids, once each. A kit of more than 64 parts has that file written from its stored solids by a worker process that runs no code, held to `CADLESS_WORKER_WHOLE_MEMORY_BYTES` and `CADLESS_WORKER_FILE_MAX_BYTES`; a kit whose solids are past this is imported without the file, and the answer says so. The API and the worker each hold a request of this size while it is sent and read. Set it the same for both |
| `CADLESS_WORKER_WHOLE_MEMORY_BYTES` | `536870912` | The memory the worker lets the process that writes an imported kit's whole STEP take past what the kernel holds once loaded; past it the process ends, and the kit is imported without the file, the answer saying so. A setting of its own, so that a large kit's whole gives no measurement a larger budget; the worker starts the process only where its memory cap has room for it, and runs nothing beside it. `RUNBOOK.md` has what a kit of about 550 parts takes |
| `CADLESS_IMPORT_KIT_WHOLE_MAX_PARTS` | `2000` | The most parts of an imported kit whose whole STEP is written from its stored solids; a kit of more parts is imported without the file, and the answer says so. `0` writes none for any kit of more than 64 parts |
| `CADLESS_SLICER_MAX_BYTES` | `268435456` | The largest G-code file the slicer may write, held while it writes it; a print whose G-code would be larger fails, saying so. Kept below the host's file-size limit, or the start is refused |
| `CADLESS_SOLID_STORE_GRACE_SECS` | `3600` | The least time a stored solid no one holds is kept after it was last stored, found or read, and how old what a cut-short put left must be before it is removed, at startup's sweep too; at least 60. The API collects at startup and this often after |
| `CADLESS_SOLID_STORE_UNHELD_MAX_BYTES` | `1073741824` | The most bytes the stored solids no one holds may take, those within the grace period included, before the least recently used past it go; they are kept for a later build that makes one again. Held solids count for nothing here. `0` keeps none past the grace period |
| `CADLESS_ASSEMBLY_ENABLED` | `false` | Lets a turn ask for a part split into interlocking pieces that fit the printer's bed (the chat's **Assembly** toggle) |
| `CADLESS_AGENT_NODE_TOOLS` | `false` | Lets a chat turn write a model of several parts as a tree, one leaf or placement at a time (outline, write_leaf, edit_leaf, ...), rather than as one script |
| `CADLESS_PROXY_PORT` | `8800` | Published port |

---

## Layout

| Path | Purpose |
|---|---|
| `cadless/` | Core: provider seam, prompt assembly, validation, execution worker, exporters, repair loop, item keys |
| `cadless/catalog/` | Catalog loading, packing and the item manifest |
| `backend/` | FastAPI layer — persistence and the generation API |
| `frontend/` | Vite + three.js client |
| `worker/` | Execution-worker container |
| `infra/` | Compose and proxy configuration |

---

## Documentation

The layout table above is the surface; the deep dives live in [`docs/`](./docs/):

- [Architecture](./docs/architecture.md) — the system boundaries, hard
  constraints, runtime topology, and end-to-end execution flow
- [The generation pipeline](./docs/pipeline.md) — the generate → validate →
  execute → repair loop, its progress events, and every thread/process
  boundary
- [Extending the engine](./docs/extending/) — step-by-step guides for adding a
  model provider, an export format, a catalog item or a catalog domain, for
  changing validation, the worker or the exporters safely, and the item key
  definitions
- [Decision records](./docs/adr/) — why the provider seam, the sandbox
  layers, additive embeddings, the local-first posture, the best-of-N judge and
  the identity seam are the way they are, and what this repository is and is not

## Contributing

Issues and pull requests are welcome — see [CONTRIBUTING.md](./CONTRIBUTING.md)
for the dev setup, the test suite, and the DCO sign-off (`git commit -s`).
The short version: `make test` and `make lint` before opening a PR, and CI
additionally runs a leak guard that keeps credentials and internal references
out of the tree. Conduct is covered by the
[Code of Conduct](./CODE_OF_CONDUCT.md).

## License

MIT — see [LICENSE](./LICENSE). Bundled catalog items and their provenance are
listed in [CREDITS.md](./CREDITS.md).
