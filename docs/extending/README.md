# Extending Cadless

The engine is built around a handful of deliberate seams. If what you want to
add fits one of them, the change is small and local — these guides are the
procedures for each.

| You want to | The seam | Guide |
| --- | --- | --- |
| Support a new model backend | `ChatProvider` protocol + `register_provider`, or the `cadless.llm_providers` entry-point group from a package of your own | [llm-provider.md](./llm-provider.md) |
| Add an artifact format (STEP, GLB, STL, OBJ, …) | the `EXPORTERS` registry | [core-modules.md](./core-modules.md#adding-an-export-format) |
| Add a catalog item | a directory with a `manifest.json` | [catalog.md](./catalog.md) |
| Add a catalog domain | `register_domain` | [catalog.md](./catalog.md#adding-a-domain) |
| Change what generated code may do | the policy data in `api_subset.py` | [core-modules.md](./core-modules.md#changing-the-validator) |
| Change how generated code is executed | `run_code` and the worker | [core-modules.md](./core-modules.md#changing-the-worker) |
| Add API routes from a package of your own | the `cadless.routers` entry-point group | [below](#adding-routes-and-panels-from-outside-this-tree) |
| Add a panel to the left rail | `registerPanel`, plus `src/plugin.ts` and `src/plugins/` from outside this tree | [below](#adding-routes-and-panels-from-outside-this-tree) |
| Put a control at the foot of the rail | `registerRailControl` | [below](#adding-a-control-to-the-foot-of-the-rail) |
| Offer a way out of a chat turn your server refused | `registerChatRemedy` | [below](#offering-a-way-out-of-a-refused-chat-turn) |
| Put a header on every API call the front end makes | `registerRequestHeaders` | [below](#adding-a-header-to-every-request) |
| Say an item can arrive a new way | `register_origin` | [below](#recording-what-your-build-knows) |
| Place a package your build fetched | `backend.routers.packages.place_package` | [below](#recording-what-your-build-knows) |
| Fetch the items a thin package names by key | `register_item_resolver` | [below](#recording-what-your-build-knows) |
| Remember something about a project | `Store.record_plugin_data` | [below](#recording-what-your-build-knows) |
| Host this for more than one person | `register_principal_resolver` | [below](#saying-who-is-asking) |
| Name a part or an assembly by what it is, from code of your own | `cadless.item_key` (standard library only) and its shared test vectors | [item-keys.md](./item-keys.md) |

Ten of these are registries you extend with a single entry, one is a protocol
you satisfy by writing a class, one is a place to keep your own record, two are
a library and a function you call rather than extend, one is the worker itself,
and the rest are data or a directory on disk. None of them requires touching
the pipeline.

## Adding routes and panels from outside this tree

These two seams are for a build that installs *beside* this one rather than
editing it — the case where you cannot add a line to a list in here because the
tree is not yours to change. A model backend arrives the same way, through the
`cadless.llm_providers` group; that one has its own guide in
[llm-provider.md](./llm-provider.md#shipping-it-in-your-own-distribution).

**Backend.** `backend/app.py` includes every router advertised under the
`cadless.routers` entry-point group, after the ones this tree ships. In your
own distribution's `pyproject.toml`:

```toml
[project.entry-points."cadless.routers"]
my-feature = "my_package.routers:router"
```

The value resolves to a FastAPI `APIRouter`. Two things worth knowing:

- **Registration order is registration order.** The built-in routers are
  included first, so an advertised router can add paths but cannot shadow one
  this tree already serves.
- **A router's own `lifespan=` runs.** `include_router` merges it into the
  app's, so an advertised router can do startup housekeeping — warming a pool,
  reconciling with a service it owns — without this tree knowing about it. No
  router in this tree passes one today, so the mechanism is stated by
  `backend/app.py` rather than shown by an example: it merges the lifespan and
  wraps it (`_contained`). A failure while starting is logged and contained —
  it costs that router its routes, and the app still boots.

  This example used to be "sweeping what a killed run left staged". That one is
  now the app's own: it walks the artifact tree at startup and logs how many
  files nothing refers to and how much they hold. It **deletes nothing** —
  `CADLESS_SWEEP_ON_START` takes `report` (the default) or `off`, and there is
  no value that removes anything. An add-on wanting its own housekeeping still
  does it here; it should not expect to be the only thing looking at that
  directory.

**Frontend.** Same idea, different mechanics — and the difference is the whole
reason it looks the way it does. Python finds an installed distribution at
runtime; a bundle cannot. JavaScript that nothing imports is not in the build,
so `registerPanel` — an ordinary function call — would never run. Discovery has
to happen while the bundle is assembled.

So place the panel under `frontend/src/plugins/<name>/register.tsx`:

```tsx
import { CubeIcon, Panel, registerPanel } from "../../plugin";

registerPanel("my-feature", {
  label: "My Feature",
  icon: <CubeIcon />,
  render: () => <Panel title="My Feature">…</Panel>,
});
```

`frontend/src/panels/plugins.ts` reads that directory with `import.meta.glob`
at build time. Things worth knowing:

- **The directory is git-ignored**, and does not exist in a plain checkout.
  A pattern matching nothing compiles to nothing, so the ordinary build is
  unaffected — that case is pinned by `plugins.test.ts`.
- **Exactly one directory deep.** The pattern is `plugins/*/register.{ts,tsx}`,
  so `plugins/acme/register.tsx` is found and `plugins/@acme/panel/register.tsx`
  is not. Nothing reports the miss — the same "matches nothing is normal" rule
  that makes the empty case work also makes a misplaced panel simply absent, so
  check the depth first when a panel does not appear.
- **Import from `src/plugin.ts`, not from the tree.** That file *is* the
  contract: what it exports is public API, and what it does not is internal and
  will move. It says in its own header what is deliberately withheld and why —
  the 3D viewport store, and the app's state and bootstrap. Read it there rather
  than here; this list has been wrong before, and the file is the thing that
  cannot be.
- **A capability is offered where the handle is withheld.** The pattern is worth
  recognising, because "the store is not exported" does not mean the feature is
  unavailable. Showing a model the machine does not hold yet is `showPreview` /
  `clearPreview` / `usePreviewing` while `viewportStore` stays private; opening
  and cloning a project is `useProjectActions` while `useApp` stays private. So
  if you need something that is not there, ask for the narrowest capability that
  does what you want rather than for the handle behind it — and add it on
  purpose rather than reaching around the contract.
- **The check is mechanical, not editorial.** `.eslintrc.cjs` refuses any import
  from `src/plugins/**` that is not `../../plugin`, so a reach-around fails
  `npm run lint` in the build that has to notice it rather than at some later
  upgrade that broke no promise.
- **Registration order is rail order**, and plugins register after the
  built-ins. Registering an id that is already taken replaces it, so a build can
  substitute a panel as well as add one — and a replacement keeps the slot the
  original held rather than moving to the end, because the registry is a `Map`
  and setting an existing key does not reorder it. So a new id lands at the
  bottom of the rail while an override stays where the panel it replaced was.

## Adding a header to every request

`registerPanel` above lets your bundle draw. `registerRequestHeaders` lets it
put a header on the API calls **this tree's own code** makes — the ones you
cannot reach, because they are named per endpoint inside `src/api.ts` and are
deliberately not exported.

```ts
import { registerRequestHeaders } from "../../plugin";

registerRequestHeaders(() => {
  const key = sessionStorage.getItem("my-build.key");
  return key ? { "X-My-Build-Key": key } : {};
});
```

It returns a withdrawal, so a build can take a source back. Your function is
asked **once per request**, not once at registration, which is what lets the
value change while the page is open.

The engine never learns what a header means. It merges what you return and
sends it; nothing here inspects a name or a value.

Five things decide whether this seam fits what you want:

- **Your header does not beat the call's own.** The order is this tree's
  default, then contributed, then whatever the call itself spelled out. A route
  that sets its own content type keeps it — `importCatalog` sends
  `application/octet-stream` and a contributor cannot take that away, because a
  build that could would have that import refused with a 415.
- **Names are case-insensitive**, and the last source to write one wins whatever
  case it used. Two sources spelling one name differently do not both go.
- **It reaches the `fetch` calls in `src/api.ts` and nothing else.** Not the
  progress streams: those are opened with `EventSource`, which carries no custom
  header in any browser. Not the artifact download, the model the viewport
  fetches, or a thumbnail an `<img>` asks for. **A deployment that gated every
  route on a contributed header would break downloads and previews as well as
  the streams** — gate the routes you can reach, or use a different transport.
  Putting the value in a query string instead is not the workaround it looks
  like: it writes whatever the header carries into every access log between the
  browser and the server.
- **A source that throws is not caught**, and the throw reaches the screen
  through `errMessage`. If yours holds a credential, keep it out of the message
  you throw. A value the *runtime* rejects — a name that is not a token, a value
  with an interior CR, LF or NUL — is caught for you instead and re-raised
  naming the header and never its value, so a stray newline in a key does not
  put the key on screen. That holds for the headers you pass to `request`
  yourself as well as the ones you contribute. Nothing goes half-applied either
  way: both happen before the merge and before the request, so no request is
  sent.
- **`request` refuses a path that does not stay under `API_BASE`.** Your own
  calls through it are checked by resolving the URL rather than reading the
  string, so a spelling that only looks rooted is refused on the resolved
  answer rather than the spelling: `/\host/x`, and paths carrying a raw tab or
  newline, resolve protocol-relative and leave the origin whenever `API_BASE`
  is a path rather than a whole URL. It is also checked as an intermediary
  would read it, so an escaped separator cannot climb out (`/..%2f..%2fadmin`)
  while an escaped separator that stays inside a segment still goes. Under a
  base that names a path, a sibling that merely begins the same way
  (`/apps/cadless/api-admin` beside `/apps/cadless/api`) is outside it and
  refused. That refusal is a plain `Error` rather than an `ApiError`: nothing
  was sent, so there is no status. What it rules on is where the request is
  *sent* — a redirect the API base answers with is followed, header attached,
  and nothing here sees the second hop. The redirects reachable from the API
  base are Starlette's trailing-slash ones and stay on it; a deployment that
  adds one going elsewhere owns that.

## Adding a control to the foot of the rail

`registerPanel` puts an icon in the rail that opens a flyout. `registerRailControl`
puts a **whole control** at the rail's foot — something that is not an icon
opening a panel. It is where a hosted build puts what it has to say about who
you are.

```ts
import { registerRailControl } from "../../plugin";

import { Account } from "./Account";

registerRailControl("account", { render: () => <Account /> });
```

It returns a withdrawal, so a build can take a control back. Registered controls
sit above the help button and the theme toggle, which this app keeps to itself —
those two stay at the foot in every build, so your control does not move when a
second one is installed.

Four things decide whether this seam fits what you want:

- **Return an element; do not call hooks in `render` itself.** The rail mounts
  what you return as a component, so it has a hook scope of its own and its state
  survives the rail re-rendering. Hooks called directly inside `render` would
  belong to the rail instead, and installing a second control would then be
  "rendered more hooks than during the previous render". `eslint` catches this
  where you write it.
- **Register at module load**, the same rule panels follow. The rail reads the
  registry while it renders and subscribes to nothing, so a control registered
  after first paint stays invisible until something else re-renders the rail.
  Whether somebody is signed in belongs *inside* your control, not in whether you
  registered it.
- **Size for the rail, not for a panel.** It is 48 wide, and 56 with 44-wide
  buttons where the pointer is coarse. The seam supplies no sizing; the wrapper
  it puts you in centres you and nothing else.
- **A control that throws takes the app's chrome with it.** There is no error
  boundary around it — the same as for a panel's `render`.

Order is registration order, and for a composed build that is the alphabetical
path order `import.meta.glob` walks. Registering under an id that is already
taken replaces it, so a build can ship its own version of another's control.

## Offering a way out of a refused chat turn

A build that gates chat on its own server — a model key the person has not set,
a limit they have reached — refuses the `POST /projects/{id}/chat` request
before any stream opens. The chat shows that refusal as a stopped turn: the
`detail` of the response's JSON body as its sentence, with Retry and Edit prompt
under it. **Write the sentence for the person reading it** and put it in
`detail`; the reason phrase is no substitute, because HTTP/2 carries none. A
body with no usable `detail` is shown as the reason phrase, or as a sentence
naming the status where there is none.

`registerChatRemedy` adds one button ahead of Retry, for one status:

```ts
import { registerChatRemedy } from "../../plugin";

registerChatRemedy(402, { label: "Add a model key", panel: "settings" });
```

Pressing it opens the panel registered under `panel` — the same flyout the rail
opens — so the button can do nothing the rail could not already do. Four things
to know:

- **Pick a status only your server sends on that route.** A remedy is keyed by
  status alone, so it shows for every refusal with that status — and the engine
  refuses chat itself too, for a missing project, a read-only catalog item, a
  malformed request or an identity it cannot establish. For the same reason the
  button is a hint, never evidence of who refused.
- **The panel has to be registered.** A remedy naming an id no panel answers to
  draws no button, rather than one that opens an empty flyout.
- **One remedy per status.** Registering for a status that already has one
  replaces it, and the call returns a withdrawal that a later registration under
  the same status outlives.
- **Register at module load**, as panels do. A refused turn reads the registry
  when it renders.

Retry sends the same message again, so once the person has acted on the remedy,
one press finishes what they started.

## Recording what your build knows

A build that fetches items from somewhere has two things to write down that this
engine has no business understanding: where an item came from, and what it
remembers about a project. Both are seams rather than columns, because a package
installed beside this one cannot add either.

**Where an item came from.** `cadless.catalog.origins` holds
`register_origin(Origin(key, label, sort_order, reader))`. This engine ships
`local` (everything that did not arrive) and `file` (a package handed over
directly); register yours at import, the way a router registers itself:

```python
register_origin(Origin(key="depot", label="Depot", sort_order=10, reader=_read))
```

The `reader` is the part that matters. Given an item's `source.json` and the
licence already read out of it, it returns an `ItemOrigin` if the item is one of
yours and `None` otherwise. **Whatever your fetch writes, your reader reads** —
the sentence, the key, the shape of the ids. Keeping both halves together is the
whole point: an engine holding one of them would be holding a vocabulary for an
arrival it does not implement, and moving one without the other makes every item
received before the move stop being recognised.

Pass what you want recorded through `place_package(..., recorded={"depot":
{...}})`, keyed by your origin. Keys this engine writes itself are refused
rather than silently overwritten — a provenance record must stay what the import
witnessed.

Two things follow from this that are worth knowing before you rely on them:

- **An item recorded by a build that is not installed reads as `unknown`, not
  `file`.** Calling it `file` would claim it was handed over directly, on the
  strength of not recognising it, and the same item would change its story
  depending on which build opened it.
- **`/catalog/origins` answers the keys and labels**, and `/catalog/origins/
  {kind}` answers which items are already held from one of them. The frontend
  reads both rather than keeping its own table, so a registered origin is
  spelled correctly wherever an item shows it, without this tree being edited.

**Placing what you fetched.** Hand the bytes to
`backend.routers.packages.place_package(request, store, payload, origin=...,
recorded=..., expected_digest=..., overwrite=...)` rather than checking them
yourself: it is the import route's checks, one copy of them. `store` is the
caller's view (`get_store`), `origin` a label for the provenance sentence
(`label_for` trims your text to one), `recorded` plain JSON of at most 16 KiB
(anything else is a `ValueError`), `expected_digest` what your source says the
package hashes to, and `overwrite` the person's answer about replacing an item
already here (never a default). It takes both package formats:

- **Format 1** is checked, every step rebuilt on the build worker unless a
  signer the operator trusts signed it, and placed and loaded as a catalog
  item.
- **Format 2** (a closure by key) is taken as `POST /packages/import` takes it:
  a thin package's items filled from the caller's holds or your resolver, and
  refused naming the keys where there is neither; every item read strictly,
  gated and kept under its key, held by the caller within their quota; and the
  root opened as a catalog item whose one version is the closure's flattened
  script, holding the root's node and its domain's scale. Your `recorded`
  travels with it as with format 1. The answer adds `root` and `keys`, and its
  `digest` is the format-2 package's, the one your `expected_digest` is
  checked against.

Either way the item is a read-only catalog item, as every placed package is;
a person edits a copy. It lands in the caller's own catalog. A principal your
resolver names has one of their own, which only they read, as a local
install's catalog is its user's: a folder, a ledger and rows of theirs. This
machine's own user (the catalog CLI, an unhosted build) places into the shared
one, which every principal reads. So two principals may each hold an item of
one id, while an id the bundled or the shared catalog holds is taken for
everyone (409). Its `source.json` records who placed it (`installed_by`, a key
of this engine's own), and only they may replace or remove it: an `overwrite`
of an item someone else placed is refused (403) without saying whose it is, a
`DELETE /catalog/{id}` of a shared item by a principal is refused (403), and
another principal's item is not there to remove (404). An item placed in the
shared catalog before installers were recorded is replaced or removed only by
this machine's own user, which no resolver can answer as
(`python -m cadless.catalog remove --id <id>`). A call holds a place
among the packages arriving and waits for its turn at the import gate no
longer than the route's jobs do, nor past the app's shutdown. A refusal is an
`HTTPException` with the status the route would answer:

| Status | Meaning |
| --- | --- |
| 400 | the package refused for what it carries, or its digest not the one expected |
| 403 | an `overwrite` of a bundled item or of one another caller placed; nothing removed |
| 409 | an id already here, without `overwrite` |
| 413 | past a size cap or the caller's quota |
| 429 | the caller already holds a place among the packages arriving (one each, but for this machine's own user); send it again after `Retry-After` |
| 500 | this machine could not write its catalog or store; not the package's fault |
| 503 | busy, nothing written: no place among the packages arriving, no turn at the gate in time, the build worker busy, or the app shutting down; send it again after `Retry-After` |

Releases up to 3.2.0 refuse format 2 here.

**Where a thin package's items come from.** A format-2 package may name items
by key and carry none of their files. The importer fills each from the
importer's own holds, and fetches the rest through
`cadless.catalog.resolvers.register_item_resolver(resolver)`: given a key, your
resolver answers the item's files by their names in the package layout
(`item.json`, and a solid's `steps/recipe.py`), or `None` where your source has
no such item. With none registered, such a package is refused, naming the keys.
What you answer is read exactly as a carried item is: its key recomputed and
held to the one asked for, the same caps, the same code gate, before anything
is written. Three things are yours to keep:

- **Answer only from a source every caller may read.** The importer asks your
  resolver for whoever is importing, and it does not say who: a resolver that
  reads the installation's shared item store, or another principal's imports,
  hands one person's items to anyone who names their keys. Answer from a public
  catalog, or from nowhere.
- **Enforce your own network timeout.** Your resolver runs on a small pool of
  its own. All of one package's fetches share a deadline: a call still waiting
  then is abandoned and the import refused, so it gives back its admission
  place, but the call runs on, holding a thread, until it returns. While a few
  such calls are still running, every import naming an item to fetch is
  refused as unavailable, so a source that hangs stops thin imports for all.
- **Failure is a refusal.** An `OSError` (a timeout among them) is answered as
  the source being out of reach; any other exception refuses the item, and
  only its kind reaches the log.

**What you remember about a project.** `Store.record_plugin_data(project_id,
plugin, data)` and `Store.plugin_data(project_id, plugin)` are a slot per build
per project. It replaces rather than merges, keys by your build so two of them
cannot overwrite each other, and goes away with the project. This engine never
reads what you put there.

## Changing a version's tree by route

A version that records a tree of nodes is read and changed by route. Every
change writes a new version and leaves the one changed as it was.

| Route | Does |
| --- | --- |
| `GET /versions/{id}/nodes`, `GET /versions/{id}/nodes/{path}` | read the tree, or one node of it |
| `POST /versions/{id}/nodes/{path}/reparametrize` | build one leaf with other params |
| `POST /versions/{id}/nodes/{path}/members` | add a member: a copy of a node of the tree, or a recipe |
| `POST /versions/{id}/nodes/{path}/split` | cut a leaf at a seam into two members |
| `PATCH /versions/{id}/nodes/{path}` | move or recolour a member |
| `DELETE /versions/{id}/nodes/{path}` | remove a member |
| `POST /versions/{id}/rerun` | build the version again; one that records a tree is rebuilt from it |

**A change answers `200` or `202`.** A change builds what it touched and writes
the tree's script again, which for a kit of hundreds of recipes takes minutes,
longer than a proxy holds a request. Each of the changing routes above waits
20 s for its change. One that ends within the wait is answered `200` with the
body the route has always answered. One that does not is answered `202` with
`{"id": "...", "state": "pending"}`, and goes on: read
`GET /versions/jobs/{id}` until its `state` is

- `done`, with `result` the body the route answers with; or
- `refused`, with the `status` and `detail` the route would have answered, and
  `retry_after` where that answer said when asking again may work.

**A client that takes `202` for the answer reads a change as made that is not
made yet.** It reads `{"id", "state": "pending"}` as a success with no
`version` in it, while the change goes on and its version becomes the
project's current one. Sent again because nothing seemed to come of it, the
change is made twice: a second version, and for an added member a second
member. The job is the caller's own: any other caller, an id never issued
and one already dropped get the same `404`. A settled job is kept for 30
minutes, and none across a restart. A job holds the id of the version it wrote,
not its answer: `result` is made when the job is read, from what its reader may
read then, so a version deleted since is the `404` its own route gives. A
change answered by its request leaves no job. A change runs to its end whether
or not its request, or anyone reading its job, is still there, and a re-run of
a version that records no tree is answered in its request as before.

A change is stopped, and its job `refused` with `504`, once it has run for
longer than its clocks add up to (645 s as shipped: the wait for a place, the
build and its storing, and the writing of the script). It has then written
nothing: the deadline is looked at only until a change begins to write its
version, and one that has begun is left to finish. An API that stops tells each
running change so: one that has written nothing writes nothing and is refused
`503`, and one already writing its version is waited for 4 s and then cancelled.

**`503` with `Retry-After` means busy, nothing written.** Two changes are made
at once, everybody's, a chat turn's tree and a re-run of a tree among them; a
third waits 5 s for a place, and a free place goes to whichever has waited
longest. Where the build tells its callers apart
(`register_principal_resolver`), one caller holds one place at most, so that a
kit's change, minutes long, never keeps every other caller out; its next
change waits while another caller's takes the place left, and is told that it
is its own change it waits on. Such a caller has one change in a place and one
waiting; a third at once is refused without a wait. A build with one principal
for everybody gives that principal both places and bounds it only as the
machine is bounded: sixteen changes running or waiting at once, the
seventeenth refused without a wait. Send it again after the seconds
`Retry-After` names.

A panel calls these routes with `changeRequest` from `src/plugin.ts` rather
than `request`: it reads a `202`'s job to its end and returns the route's body,
or throws the `ApiError` the route would have, or `ChangeLost` where it lost
track of a change that may still be written.

### The parts of a version kept in solids

`parts` in a version's answer lists the parts it holds a file for, and every
`index` in it is one `GET /versions/{id}/artifacts/{kind}/{index}` serves. A
version kept in solids alone (an imported kit, and every node edit of one)
keeps a file of each distinct solid and none of any part, so its `parts` is
empty while `parts_held` counts them. `GET /versions/{id}` then also answers
`kept_parts`: each part with its `index`, `name`, `path`, `color`, the `solid`
it places and its `location`, twelve numbers in millimetres. One answer lists
the first 256 of them (`schemas.MOST_KEPT_PARTS_LISTED`) and says how many
there are in `kept_parts_total`; read the rest from
`GET /versions/{id}/kept-parts?start=N`, which answers `total`, `start` and the
`parts` from the `start`-th on, 256 at a time. Fetch a kept part
by its solid, never by its index: `GET /versions/{id}/artifacts/solid_glb/{solid}`
draws it, and `GET /versions/{id}/solids/{solid}/file/{step|stl|3mf}` saves it.

`kept_parts` is absent from any other version, from an unverified preview, and
from every version in `GET /projects/{id}/versions`, where a kit's hundreds of
parts would be sent once for each of its versions.

## Saying who is asking

The engine has no accounts and does not want any. What it has is a way to be
*told* who is asking, so a build hosting it for several people can keep their
work apart while the tool on one machine carries on with nothing configured.

Register a resolver at import — the same moment `register_origin` runs, and for
the same reason:

```python
from cadless.identity import Principal, register_principal_resolver

register_principal_resolver(lambda request: Principal(session_user_id(request)))
```

The argument is the incoming request; what you do with it is entirely yours.
Read a cookie, introspect a bearer token, ask your own service — the engine
never sees any of it. What comes back is a key it compares for equality and
files rows under, plus a label for display.

Things worth knowing before you rely on it:

- **The key must be stable for the same person.** Change it and the work filed
  under the old one becomes invisible rather than reassigned. Use whatever your
  side already treats as permanent.
- **A second registration is refused** unless you pass `replace=True`. This is
  stricter than the other registries on purpose: two add-ons disagreeing about
  who the caller is would answer the security question twice and use whichever
  imported last, and neither would be able to tell it had lost.
- **Keys beginning `cadless:` are refused.** They name the engine's own rows —
  the build's, and the single user of an unhosted build — and a resolver that
  could claim one would read across everybody.
- **A resolver may be async**, for the case where saying who is asking means a
  round trip.
- **Failure is a refusal, not a fallback.** A resolver that raises answers 503
  rather than quietly returning the local user, because a fallback would mean a
  broken sign-in silently reduced the whole installation to one shared identity
  and everybody read everybody else's work while the app answered normally. For
  the same reason, set `CADLESS_REQUIRE_IDENTITY=1` on a hosted deployment: the
  app then refuses to start if no resolver is registered, instead of starting
  with the engine's local default.

**What is scoped, and what is not.** Projects and everything hanging off them —
versions, artifacts, chat, per-build records — are scoped, as is the distilled
knowledge base, because what it returns is quoted to the model as grounding.
Routes reach rows through a per-request view that has no way to widen itself, so
the scoping is not something a route can forget.

Reading the build's rows is not permission to change them — the two rules are
separate, and the write one is narrower by exactly the build's own key. So a
principal cannot rename or delete what every other principal reads, and that
holds for every write rather than for the ones somebody remembered to guard.

A catalogue item is deliberately **not** per-person: both directories the loader
walks are shared, so an item belongs to the installation and is read by
everyone. Customising one is a clone, and the clone is yours.

Three things remain installation-wide and are not this seam's to fix:
`settings.json` (one file, so one save changes the model and budget for
everyone), the artifact blob directory, and **who may curate the catalogue**.
A build that stores a credential of its own in that file adds a fourth. Blob *access* is gated in SQL, so the flat
layout leaks nothing by itself — but a build that serves those files by some
other route of its own would bypass the gate.

The first of those is **refused rather than shared once you set
`CADLESS_REQUIRE_IDENTITY`**: `POST /settings` then accepts nothing, because one
file for the installation means one visitor's save is everybody's, and the
credential being written is yours rather than theirs. Configure a hosted build
from its launch environment. `GET /settings` still answers — the panel renders
from it — and still reports only whether each key is set. The chat does not
read its switches there, because a hosted build's front door may refuse every
settings route: it reads `forge_enabled` and `assembly_enabled` from
`GET /printing/capability`, so with `CADLESS_REQUIRE_IDENTITY` set the chat still
offers Forge while `CADLESS_FORGE_ENABLED` is on and Assembly while
`CADLESS_ASSEMBLY_ENABLED` is on.

The last one needs a decision from you if you host untrusted callers.
`POST /packages/import` and `DELETE /catalog/{id}` act in the caller's own
catalog: what a principal receives is theirs alone, and the shared catalog
every principal reads is written only as this machine's own user, which no
resolver can answer as (the catalog CLI's `import` and `remove --id` on the
server). What an import spends is still shared: the build worker's time, and
the store's caps, counted over every caller. This engine has no notion of
privilege and will not invent one, so it cannot tell a caller who may spend
that from one who may not — **gate or replace those two routes** where that is
yours to decide, and any curating route your own build adds, which this seam
lets you do without editing this tree. An import answers with a job, and `GET /packages/import/{job_id}` reads it
only for the principal your resolver named when it was started, so that read
needs no gate of its own for access. It is still a route the engine serves: a
gate that rules on every route, and refuses to start, or refuses requests,
while one is unruled, must rule on it. `POST /packages/import` answers `202` with the job's id before
the item is written and before a line of the package's code is read, and the
item it used to answer `200` with is now the job's `result`, so anything that
posts a package and expects the item at once reads the job until it is `done`
or `refused`. A package whose code the gate refuses is a `refused` job, not a
refused `POST`.
[ADR-0006](../adr/0006-identity-seam.md) records the reasoning.

One more thing worth knowing: your resolver's exception text reaches the log.
Do not interpolate the credential you were introspecting into the message.

## Before you start

- **Read the architecture first.** [architecture.md](../architecture.md) maps the
  components and states the layering rules these guides assume — particularly
  that vendor SDKs stay inside `cadless/llm/providers/` and build123d stays
  inside the execution child and the exporters.
- **The decision records explain the why.** These guides tell you what to do;
  [adr/](../adr/) tells you why the seam has the shape it does. Where a guide
  would repeat an ADR, it links instead.
- **You do not need an API key.** The bundled `fake` provider makes the whole
  suite runnable offline, and the catalog CLI's verbs
  paths never call a model.
- **Set up and sign off** per [CONTRIBUTING](../../CONTRIBUTING.md): `make
  install`, then `make test` and `make lint` before opening a pull request, with
  every commit signed off (`git commit -s`).

## If your change does not fit a seam

Some changes genuinely need to reach into the pipeline, the API layer or the
frontend. That is fine — but it is worth opening an issue first to agree the
shape, because those areas have fewer guardrails and a bigger blast radius than
the seams above.
