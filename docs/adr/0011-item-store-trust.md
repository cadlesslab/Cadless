# ADR-0011: The item store keeps only what the engine measured

## Status

Accepted. Extends [ADR-0003](./0003-three-layer-sandbox.md). The engine's worker
and its compose stack hold rule 1. A build run in the API's own process, with no
worker configured, holds none of it; neither does a worker given the data
directory while `CADLESS_WORKER_STAGING_DIR` is unset, which the API warns of at
startup; and a stack that reaches the worker over a network the API's port is on
leaves a build that port.

The package import holds rule 2 for the package format that exists today, whose
steps are whole scripts with no per-part recipe and no poses, all but its limit
on starving other builds. It rebuilds every step
on the worker, one at a time, under caps on its steps, their code, their parts
and what it keeps, and a time budget for the whole import, keeps only what that
rebuild wrote and measured, refuses a step whose solid the kernel's checker
finds not valid or that encloses no volume, as measuring it again would, where
the worker reports it, keys
each step from its script with the toolchain the worker says it built the step
on, taken only where it is the API's own toolchain for that script, leaving a
step unkeyed where the worker names none in the form the key library writes,
or another than the API's, and refuses a package when there is no worker. On
a worker that takes one build at a time, as the compose stack's does, each step
holds the only slot for up to the bake clock, and a build someone is waiting on
is refused once its own clock runs out waiting. A kit's item key waits for the
store. A package signed by a signer the deployment configures
(`CADLESS_TRUSTED_SIGNERS`) is kept as signed instead of rebuilt where the
signature verifies over its purpose, signer and algorithm, the package digest
and each part file's sha256, leaf key and toolchain, and every step has a leaf
key, names a part file and was signed on the API's own toolchain. A signature
naming no readable signer, or an unconfigured one, counts for nothing, and one
whose steps have no leaf key, name no part file or were signed on another
toolchain is rebuilt;
any other failure of a configured signer's signature refuses the package. A
signed item keeps the values the package's manifest states (each step's
volume, box and part names) and the package's own assembly motion, checked for
its format only, rather than measuring them again: for signed items the rule
that what enters the store is measured is waived in favour of the signer's
word. Withdrawing a signer, or replacing its key, makes each catalog item
accepted on its signature an unverified preview again, as below, until it is
imported again and rebuilt; copies and branches already made from one are not
recalled, and the operator retires them.
An item imported before the import rebuilt is served only as
an unverified preview until it is removed and imported again: from a route of
its own (`/versions/{id}/preview`), for viewing only, after a format check and
under size caps, never printed, copied or branched, and with no size reported as
measured. A copy or branch an earlier release made of one is a preview the same
way, version by version: each version it copied is marked once, at the first
start, and so is each version a copy made whose original was gone by then, which
nothing is left to vouch for. Running a version again ends its mark.

The solid store exists (`cadless/solid_store.py`), keyed by leaf key, or by
part key for one solid of a build of several. It files
a solid only under the key it computes from the recipe and params it is given
and the toolchain the worker names for the recipe's helpers, asked of it before
the solid is stored (`POST /toolchain`) and taken only where it is the API's own
`toolchain_identity` for those helpers, and only where the build's reply names
that same toolchain: a solid built on another, or by a build or a worker that
names none or another than the API's, is refused, and nothing is stored. So no
worker chooses a key, whatever it answers: one built from another tree than the
API's has nothing keyed or stored, and one that lies still chooses only what is
stored under the API's own key: the bytes, and what is recorded of them
(rule 2). It never stores over a sound entry it holds; one whose
files are not as its record states is replaced by the next store of its leaf,
unless a stored item is keyed by it, when the store is refused and the item has
to be retired first, as for a retirement. A record that is gone, a directory, a
link, too large, unparsable, recording no measurement, or recording meshes that
are not a level's or not its files is damage; one that fails to be read
otherwise fails the store and replaces nothing. It takes files as rule 1 takes
them out of staging, a solid held to what a measurement may send before it is
copied, but only from the API's own copy: a source whose path, followed link by
link, passes through staging is refused, as is one it cannot follow. It refuses
a root that overlaps staging. Whether the solid is the recipe's is the caller's
word. Before an entry is put in place, one that replaces a damaged entry
included, the store's own copy of its solid is sent alone to the worker and
measured there; what the worker measured is the entry's record, and a solid that
does not measure, or with no worker to measure it, is not stored. The same
request has the worker write that copy's meshes at three levels, the fine one
and two coarser, each no larger than the one finer than it; the entry holds them
and records each by its deflections and the mesher that cut it, and none is
taken from a build. A worker that writes no levels stores nothing. A test holds
every solid the bundled catalog builds at its default params to measuring as it
was built, both as the worker measures the kit the store sends, run in the
test's process, and as read back from the store. Its first writer
(`backend/version_solid.py`) is a version saved from a build, by generation, a
chat tool or a change of params, once the route that saved it has answered: the
solid that a build of one part wrote on the worker is stored without the build's
own files, unscaled and measured in its own units, under the key of the
version's script with its params typed as their literals are written, and the
version holds the node and records its key as its root. A build of several parts
is stored part by part: each distinct solid it places, once and unscaled, under
its part key -- the script's key and the solid's number among them -- measured
as any solid is; then its members nodes over them, the build as the root and
each named group as a node of its own, with a row for each member. The version
holds every one of those nodes, and records the root as its own in the
transaction that writes them, which finds every part still there; a build whose
parts are not all stored records no root and lets go of those it stored; one
cut short between two parts records no root either, and the parts stored so
far stay held for the version, so they go when it does. A build
that is more than its solids is not stored, as a solid beside other geometry is
not the build. Nor is a script no key names; with no worker nothing is stored,
and a version whose solid is not stored keeps no root and is otherwise as
before. Nor is a build whose layout lays out other parts than its version's
part list names, or whose version keeps none, as one past the list's size does
not; nor one whose groups would make more nodes than a build may have. A cloned
project's version, or a branch's first version, records its source version's
root and holds every node that version holds, in one transaction that finds
the source still holding the root and the copy still there; nothing is stored,
and the nodes stay while either version is kept. A deleted project's versions let go of the nodes they held,
and deleting it from its route retires each of those nodes that nothing holds
or is keyed by any longer, a node before its members; so is a solid stored for
a version whose project was deleted while it was being stored. A node records its recipe
without the script's comments, and without its docstrings unless a body opens
with two strings, as dropping the first would leave the second out of the key;
so no writer's comments stay in a node another version still holds. So a
build is under rule 2, its key naming the toolchain it was built on, and under
rule 3's scale, its meshes included.

Only a node no one holds and no node places is collected, and only once it has
gone unused for `CADLESS_SOLID_STORE_GRACE_SECS`, an hour by default. One with
no files, a members node, is collected then -- a members node holds one entry,
its merged coarse mesh, a preview made again whenever its tree is kept, and
the collection counts it as no file, so it never keeps the node or what the
node places; a solid only least recently used
first, while the solids no one holds take more than
`CADLESS_SOLID_STORE_UNHELD_MAX_BYTES`, 1 GiB by default, since a later build or
closure that makes it again finds it stored. A held solid counts for nothing
there: it is a user's. A node is used when it is stored, when a put finds it
stored and when a closure reads it. Whatever left a node unheld -- a let-go cut
short at shutdown, a crash between a node's rows and its hold, a closure's
leaves -- the collection reaches it. An entry whose rows were never written
goes once it is as old, looked for at startup and a grace period after: mostly
a process that ended leaves one, and a put whose rows could not be written waits
for the next start or the next put of its solid. Only where the database is in
the data directory beside the solids, and is the one the solids name as theirs:
the first to collect there, written down in `solids/recorded-by`. Any other
database has no record of them and removes none, so each test keeps its data
directory to itself; a database that replaces the one written down, rather than
sitting beside it, collects them once that file is removed. A database restored
from a backup keeps its id, and so reads every solid stored since as one with no
rows. Each
removal asks again, under the key's lock and in the transaction that removes the
rows, that the node is unheld, unplaced and unused since, so a put that records
it meanwhile, or a hold taken on it, keeps it; a put that found it stored and
had not yet recorded it is refused, and records nothing. Any holder keeps a
node, so a hold is what pins one. The API collects at startup and every grace
period after.

These writers are ordinary user builds, so they fill the store every build
shares, and the first writer of a key wins. A script that gets past the first
sandbox layer can therefore plant the solid that every later build of the same
recipe resolves to, the catalog's code included, and it is kept for as long as
any version holds it, the planting one among them. That is not covered yet.
Scoping roots to their owner, or letting only trusted builds write shared
entries, would close it.

A closure of items is built by key (`cadless/closure.py`), as a change to a
version's tree of nodes (`backend/node_edits.py`), only for a version its asker
may write. The API keys every leaf it reaches with the toolchain the worker names,
where it is the API's own, and builds nothing where it names none or another;
it reads each the store holds, and sends
the worker that solid's bytes and every other leaf's recipe with its typed
params; no label in a closure is taken for a key, and no name, colour or
placement the worker would refuse is sent. The worker, which mounts only
staging, gates each recipe by the closed-recipe rules (what they refuse, and
what they cannot, is in `docs/extending/core-modules.md`), builds it in a child
of its own, keeps it only as one solid read once that child is stopped, and puts
the whole together as it measures a kit, so a closure whose leaves are all
stored runs no recipe. Each leaf it built comes back through staging, its report
naming the toolchain it was built on, and is stored as the worker measured it
where that is the one it was keyed with; one that is not stored is named, and
the change writes nothing. The changed tree is then written with its new
version in one transaction: each members node whose members changed keyed anew
from its document (each member's name, key, pose and colour), every node of it
held for the version, and its root made the version's. Those documents name
only keys the store already holds -- leaves a closure stored or read, members
nodes kept as they were -- and one that is gone by then writes nothing. Each
members node is then given its merged coarse mesh, as a kept build's are.

Rule 3's measurement is the store's: a solid is in the store only as the worker
measured it. Nothing stores a verdict through it yet: the store records a
solid's volume, box and manifold reading and asks for no check, and the motion
an import keeps is measured by the process that ran the step's script, which
rule 3 does not accept for the store. No code holds rule 4 yet.
The four rules bind every change that writes, imports into or serves the store,
and rule 4 also binds code that exists today: the clearance shortcuts.

## Context

The engine is to keep a shared store of catalog items: kits of up to hundreds of
parts, each part a recipe, its params and the solids and meshes baked from it,
keyed by the item key
([docs/extending/item-keys.md](../extending/item-keys.md)). Items reach it from
the engine's own builds and from packages made elsewhere, and what it holds is
served to every project that uses the item. A wrong part in it is wrong
everywhere at once, so the store needs rules of its own on top of the sandbox in
ADR-0003.

What the engine did when this was decided, before any such store existed:

- **The worker can write everything on the data volume.** In the compose stack
  the worker's root filesystem is read-only, but the data volume is mounted
  read-write, and it holds everything the engine keeps: the database, the saved
  artifacts, the imported catalog, the catalog ledger and the saved settings.
  Only the first sandbox layer stands between a script and all of it. The worker
  service passes any export directory it is sent straight through. A build's
  clock kills the process it started and nothing that process started in turn,
  and the API copies a build's files out with a copy that follows links.
- **An imported package is stored as it came.** Its artifact files are written
  byte for byte and each version is filed as built, with the volume and box its
  manifest states. Nothing rebuilds a part from its recipe, and a package's
  signature entries are accepted and never read.
- **Some supplied facts are taken on trust.** A declared assembly order is ruled
  again against the solids, but an imported motion file is the author's word:
  its format is checked and its motion is never measured. The measurements the
  assembly verdict rests on are taken in the same process that ran the script.
- **"Free" is decided on the exact solids, with shortcuts.** Clearance is the
  exact boolean of the solids, and the shortcuts that end a check early use
  bounds the engine computes, never a mesh or anything declared. Some of those
  bounds enclose the solid by construction, or the part gets none. Others rest
  on the kernel's own search over a surface: the box behind the heading spheres,
  the sweep prefilter and the reach of the bore test holds every control point,
  but leaves a surface turned from a free-form profile and an offset surface to
  that search, and the heading sphere falls back to the kernel's plain box when
  that box cannot be taken. Whether the search stops short of a face depends on
  the machine the kernel runs on.

## Decision

Four rules. Each names the threat it answers, what must hold it (a requirement
on the code, not a description of today), and the test that shows it holds.
Every change that writes, imports into or serves the store keeps all four.

1. **Executing code cannot write the store.**
   - *Threat:* a script that gets past the first sandbox layer rewrites stored
     items, other projects' stored versions or the settings, or plants a file
     that the API then reads on its behalf.
   - *Must be held by:*
     - Each build is given a staging directory of its own. The worker mounts
       staging and nothing else of the data volume.
     - The worker is on no network. The API reaches it over a Unix socket in a
       volume only the two mount, and a worker whose socket a build took ends
       itself once it has answered. A build reaches staging and nothing else,
       the API's routes included.
     - The worker service refuses an export directory that is not inside staging
       once its links are resolved.
     - When a build returns, on finishing or on its clock, every process it
       started is killed with it, by a means a detached process cannot leave, so
       nothing writes into staging afterwards. A process group is not such a
       means. The worker is a child subreaper: whatever a build leaves orphaned
       is reparented to the worker and stays among its descendants however it
       detaches. It runs one build at a time, so every descendant it did not have
       before a build is that build's, and it kills them before it answers;
       a closure's leaves are that one build's, built side by side as children
       held apart from each other (ADR-0003, layer 2), and the stop of
       everything the build started runs only while none of them does. It
       refuses being traced, so a build cannot reach into it to stop the kill,
       and a worker that cannot stop everything exits at once, so a restart of
       its container ends what was left. A per-run
       control group or process namespace would hold too, but needs privileges
       the worker does not have.
     - Only the API writes the store. It copies out of staging once, into a
       directory the worker never mounts, and everything after the copy reads
       that copy. It opens the run's directory without following a link and each
       file relative to that directory, so neither can be swapped for a link,
       and takes only regular files, under fixed names, with a single link to
       them and under a size cap.
   - *Shown by:* tests that
     - the worker service refuses an export directory outside staging, including
       one reached through a link;
     - the compose stack mounts no store path in the worker, and puts it on no
       network;
     - a link planted under a fixed name, or a run directory replaced by a link,
       is refused rather than followed;
     - a detached, double-forked process a build left running is gone when the
       build returns.
   - *Not covered:* the bytes a build writes into its own files. A script past
     the first layer chooses them, and the sandbox is what decides content. This
     rule keeps such a script from reaching anything else, and rebuilding the
     item (rule 2) does not authenticate them either. A worker runs one
     build at a time and refuses another while it does, so no other run is in
     flight beside a build on its worker. Runs on different workers that share a
     staging volume are not kept apart: such a script can write into another
     worker's run while it goes.
2. **A leaf file enters the store only rebuilt by the engine, or signed.**
   - *Threat:* a package carries a solid or mesh that is not what its recipe
     builds: different geometry, a shape made to look clear of its neighbour, or
     a file made to trip a viewer or slicer.
   - *Must be held by:*
     - The importer rebuilds every part from its recipe through the sandbox and
       stores only what the rebuild produced: solids, meshes, the motion file
       and drawings. Every measured fact the item carries comes from the
       rebuild: volume, box, poses, order and verdict.
     - No solid, mesh, motion file or drawing from the package is stored or
       served unless signed as below, except as an unverified preview until the
       engine has rebuilt the package's parts or a trusted signer's signature is
       accepted. A preview is kept outside the store, served apart from the
       store's routes after a format check and under a size cap, and never read
       by a key, a verdict, a measured fact, a rebuild or a print. The package's
       recipes and params are what the rebuild runs, and its text is kept as
       text.
     - An import's rebuilds share one limit on concurrent builds with every
       other build, under a cap on parts, a total time budget for the import and
       a limit on how many slots imports hold at once, so imports cannot starve
       the builds people are waiting on.
     - The engine computes every key itself: a part's leaf key from its recipe,
       its params and the toolchain the rebuild ran on, and a kit's item key
       from the item document as rebuilt, members and poses included. A key the
       package states is never taken, and an import never overwrites an item
       stored under the same key. An operator can retire a stored item, which is
       how a bad one is recalled.
     - This holds for the package import that exists today as well as for the
       store, so the gap above closes rather than staying beside the store.
     - Later, a signature may stand in for the rebuild. It must sign the digest
       of every file together with its key and the toolchain, and each file is
       hashed against the signed digest before it is accepted. The signers the
       engine trusts come from the deployment's configuration, never from a
       package. Withdrawing one, or replacing its key, is a change to that
       configuration, and the catalog items accepted on its signature (by the
       key's recorded sha256) become unverified previews until rebuilt; copies
       and branches already made from them are not recalled, and the operator
       retires those.
   - *Shown by:* tests that
     - an import whose files differ from its recipe's rebuild stores the
       rebuild;
     - a package whose recipe no longer builds is refused, and so is one whose
       rebuild makes a solid that measuring it again would refuse;
     - a package's stated key, where it differs, gives way to the computed one;
     - a package past the part cap or the time budget is refused;
     - a signed file whose bytes differ from the signed digest is refused, and a
       signature from a signer the configuration does not name counts for
       nothing;
     - a preview is served only from its own route;
     - a copy an earlier release made of a preview, or of an original gone
       since, is served as one until its version is run again;
     - a preview past its cap or of a bad format is refused;
     - a key, a verdict, a measured fact, a rebuild or a print never reads a
       preview.
   - *Rejected:* rebuilding only what enters the new store. Items imported the
     way they are today would keep their author's word for volume and box.
   - *Not covered:* what a preview does to the viewer that opens it. A preview
     is the package's own bytes, so a file made to trip a viewer still reaches
     whoever opens one. The format check and the size cap narrow that, and this
     rule keeps such a file out of the store, its keys and verdicts, and every
     print.
3. **A supplied certificate is a hint, never a verdict.**
   - *Threat:* a package or a caller says "these parts are clear" or "this order
     works", and the store records it as measured.
   - *Must be held by:*
     - A supplied order, heading, clearance, box or depth decides only what the
       engine checks, and in what order. Whether it holds is always measured,
       and an order that binds ends the search without being taken on trust.
     - The verdict that enters the store is measured again, never taken from the
       process that ran the script, since a script that got past the first
       sandbox layer could otherwise write its own verdict.
     - That measurement runs in a fresh sandboxed child, after everything the
       build started has been killed (rule 1), and where no item script runs
       while it measures: a measuring container of its own, or a worker that
       holds no other build until the measurement returns. A script running
       beside it could otherwise reach its staging directory and forge its
       answer. It never runs in the API, so the kernel stays inside the
       execution layer as ADR-0003 requires. The worker measures under the same
       one-job guard as a build and runs no code to do it; with no worker
       configured, nothing is measured again.
     - The API sends it the solid's bytes from the API's own copy, in the
       request, so the measuring side never mounts that copy. The solids travel
       as OCCT's binary BREP, in a kit: each solid once with each part's
       groups, colour and placement, so the build's tree, and which of its
       parts share a solid, is measured again whole, and a kit that does not
       read back as that tree is refused. A solid that is not closed and valid
       is refused, though its build kept it: measured, it gives a volume of
       space it does not enclose. The scale what is measured is reported at is
       the engine's own record of the build's, never what a package says of
       itself, since a wrong one reports a solid of another size; for the same
       reason a placement may only turn and move a part. The child returns the
       verdict and the meshes it
       wrote from that same solid through a fresh staging directory, which the
       API takes by rule 1's single copy, and the API writes the motion file
       from that verdict, as it does for every build. The verdict and what is
       served then describe one solid.
     - Ordinary builds keep measuring in the process that ran them.
   - *Shown by:* tests that
     - a package whose certificate says its parts are clear while its solids
       overlap is stored with the overlap;
     - a stored verdict comes from a process that ran no item script, measured
       where no item script was running;
     - the stored meshes come from the solid the verdict was measured on.
   - *Rejected:* keeping the verdict of the process that ran the script. The
     store's trust would then rest on the first sandbox layer alone.
   - *Not covered:* whether the stored solid is the recipe's. For a build whose
     script got past the first layer it is what that script wrote, and the
     verdict is true of it; matching the recipe rests on the sandbox. Nor is the
     reading of the solid: OCCT's reader runs on bytes that a build past the
     first layer may have written. It runs in the sandboxed child under a
     build's limits and a memory limit of its own, so a fault in the reader
     costs that measurement.
4. **No mesh, hull or declared envelope decides that two parts are free.**
   - *Threat:* a bound says two parts miss when their solids touch, and a kit
     passes its check but prints fused or cannot be put together.
   - *Must be held by:*
     - "Free" is decided by the exact check on the solids, or by a shortcut
       whose bound encloses the solid by construction.
     - A bound that can fall short may only send a pair on to the exact check.
       That covers a mesh, a hull, a declared envelope, and any bound that rests
       on the kernel's search over a surface.
     - A part with no enclosing bound gets no shortcut: its pairs are measured,
       or the check stops and reports the part unchecked; it is never called
       free.
     - Before the store relies on them, the heading spheres and the sweep
       prefilter are moved onto enclosing bounds, each from a failing test, and
       so is the reach of the bore test along its axis. So is any other step
       that sizes the search from the kernel's box, such as how far the walk
       looks past a contact, unless a test shows it cannot decide "free".
   - *Shown by:* a test that stubs the kernel's box to stop short of a free-form
     face, and finds that a part touching that face is not called free on any
     heading, sweep or bore, however far the walk looks. The test stubs the box
     because a real kernel stops short on some machines and not others. A second
     test gives a part no enclosing bound and finds its pairs measured, or the
     check stopped with the part reported unchecked, never free.

## Consequences

- Importing runs each received recipe in the sandbox on arrival, where before
  only the static gate read it. It gets slower, by one sandboxed build per part
  (per step, in the package format that exists today), and a package whose
  recipe no longer builds, or builds a solid that could not be measured again
  where the worker reports it, or that is past the import's caps, is refused
  rather than stored. This reaches the import that exists today.
- A package's solids, meshes, motion files and drawings are no longer stored
  unless a trusted signer signed them; until the engine rebuilds them or a
  trusted signer signs them, they are at most an unverified preview kept outside
  the store.
- Importing needs the build worker. An engine run with no worker refuses a
  package rather than run a stranger's code beside the API.
- Each item entering the store costs one more process, to measure its verdict
  away from every item script: either a measuring container beside the worker,
  or the worker's build slots held for the measurement while it runs.
- Killing everything a build started needed no privileges: a child subreaper is
  an ordinary process. What it costs is one build at a time on each worker.
  Keeping the measurement away from item scripts may need privileges the worker
  does not have, or a container per run: a change to the container layer of
  ADR-0003.
- The worker loses everything on the data volume but staging. Anything that
  needs the rest reads it through the API.
- A part that no enclosing bound covers loses the shortcuts: its pairs are
  measured exactly, or the check stops and reports it unchecked.
- Work produced outside the engine stays out of the store until the engine
  rebuilds it or a trusted signer signs it.
- A build of several parts is stored a part at a time, each measured in turn
  under the one gate every entry takes, and all or nothing: a part that cannot
  be stored lets go of the parts stored before it. One build is stored at a
  time, so a lone put waits behind one of its parts, never the whole build,
  and a build's parts wait their turn behind lone puts rather than give way.
  At most four builds wait for their turn at once, and one more is refused, so
  the solids that waiting builds hold stay bounded. A build of many
  distinct solids still takes as many measurements, one after another, and one
  not stored within an hour of its turn is let go of whole: a build whose
  solids take longer than that to measure is never stored. And since an item is keyed by each of its parts, a damaged entry under
  one part's key, which is not replaced while an item is keyed by it, refuses
  every later store of that build until each version holding it is gone.
- The four rules are a security boundary in the sense of ADR-0003: loosening one
  is a security decision, not a convenience patch.
