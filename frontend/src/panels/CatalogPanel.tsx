/** Catalog flyout: a browsable panel over the curated benchmark projects (#21).
 *
 * Two levels rather than one filtered grid. The landing lists the domains with
 * how many items each holds and every item below as one-line rows; stepping
 * into a domain narrows the rows to it and offers its categories as chips. A
 * catalog that grows adds rows to a list, not chips to a wall above it — which
 * is what pushed the items themselves off the first screen.
 *
 * Clicking a row opens that project in the workspace (deep-links by project id
 * keep working — opening a row routes exactly like before), and the Customize
 * action (#22) clones an item into an editable copy — chat context seeded from
 * the catalog build transcript — and opens it. Fetches are paginated so the
 * panel stays responsive with hundreds of catalog items. */
import { type ReactNode, useEffect, useRef, useState } from "react";

import {
  BASE,
  type CatalogItem,
  type CatalogQuery,
  type CatalogResponse,
  fetchCatalog,
  fetchCatalogOrigins,
} from "../api";
import {
  Chips,
  ConfirmDialog,
  domainIcon,
  EmptyState,
  type Facet,
  FacetList,
  IconButton,
  ItemRow,
  Panel,
  SlidersIcon,
  TextInput,
  Tooltip,
} from "../components";
import { useStoreSelector } from "../state";
import { useApp } from "../useApp";

const PAGE_SIZE = 24;
const SEARCH_DEBOUNCE_MS = 200;

// The one origin a card stays quiet about. `local` is the ordinary case and
// covers the bundled samples, work authored on this machine, and whatever
// catalogue a deployment mounted in their place — one word for all three would
// be a claim about which of them a card is. Which origins exist, and how each is
// spelled, comes from the server: a table here would be a second copy of the
// registry and would disagree the first time a build added a way of arriving.
const UNSPOKEN_ORIGIN = "local";

/** A domain's categories past this many fold behind "+ N more": enough to
 * cover a small domain whole, few enough that a large one keeps its rows on the
 * first screen. */
const CATEGORIES_SHOWN = 5;

/** The same facets with their numbers taken off. A count that does not follow
 * a filter in force says something false beside it — the domain counts are
 * over the whole catalog whatever is searched or chosen, and the category
 * counts ignore the search text — so while one applies the facets show as
 * names, and the result count is the number on screen. */
function uncounted(facets: Facet[]): Facet[] {
  return facets.map(({ key, label }) => ({ key, label }));
}

function CatalogRow({
  item,
  domainLabel,
  originLabels,
  selected,
  onRemove,
}: {
  item: CatalogItem;
  /** Said first on the row where rows from every domain are mixed; omitted
   * inside a domain, where it would be the same words on every row. */
  domainLabel: string | null;
  originLabels: Record<string, string>;
  selected: boolean;
  onRemove: () => void;
}) {
  const app = useApp();
  const arrived = item.source && item.source !== UNSPOKEN_ORIGIN ? item.source : null;
  // An origin the server named but this build has no label for cannot happen —
  // the labels come from the same registry the source does. An item recorded by
  // a build that is not installed here answers `null` rather than a key, so
  // there is nothing to spell and nothing to guess at.
  const arrivedLabel = arrived ? originLabels[arrived] : undefined;
  return (
    <ItemRow
      title={item.name}
      selected={selected}
      meta={
        <>
          {domainLabel ? `${domainLabel} · ` : ""}
          {item.category ? `${item.category} · ` : ""}
          {item.steps} step{item.steps === 1 ? "" : "s"}
          {/* Only for the items that came from somewhere. Saying "Local" on
              every other row would put a label on the ordinary case and leave
              the ones worth noticing no easier to pick out. */}
          {arrivedLabel && <span className="catalog-card-origin"> · {arrivedLabel}</span>}
          {/* Its files are the package's own, so it is shown as a preview and
              cannot be copied: the server refuses, so no button offers it. */}
          {item.unverified && <span className="catalog-card-unverified"> · Unverified</span>}
        </>
      }
      thumbnailUrl={item.thumbnail_url && `${BASE}${item.thumbnail_url}`}
      fallbackIcon={domainIcon(item.domain)}
      onOpen={() => void app.selectProject(item.project_id)}
      actions={
        (item.current_version_id != null || item.removable) && (
          <>
            {item.current_version_id != null && !item.unverified && (
              <Tooltip label="Clone into an editable copy and start modifying it">
                <button
                  className="catalog-customize"
                  aria-label={`Customize ${item.name}`}
                  onClick={() =>
                    void app.cloneCatalogItem(item.project_id, `${item.name} (copy)`)
                  }
                >
                  Customize
                </button>
              </Tooltip>
            )}
            {/* Not for an item in the catalog the app loads at startup: it
                ships on a read-only mount, the server refuses, and clearing it
                would last until the next start. The two it is offered for are
                an item that arrived here and one whose files are gone — the
                same button, taking quite different things. */}
            {item.removable && (
              <Tooltip
                label={
                  item.files_missing
                    ? "Clear this item's leftover record — its files are already gone"
                    : "Take this received item off this machine"
                }
              >
                <button
                  className="catalog-remove"
                  // Named for what it takes rather than for the word on it. The
                  // label is the whole of what a screen reader is given here,
                  // and "Remove" in front of an item whose files are already
                  // gone describes the wrong act.
                  aria-label={
                    item.files_missing
                      ? `Clear leftover record for ${item.name}`
                      : `Remove ${item.name}`
                  }
                  onClick={onRemove}
                >
                  Remove
                </button>
              </Tooltip>
            )}
          </>
        )
      }
    />
  );
}

export function CatalogPanel() {
  const [q, setQ] = useState("");
  const [domain, setDomain] = useState<string | null>(null);
  const [category, setCategory] = useState<string | null>(null);
  const [source, setSource] = useState<string | null>(null);
  const [res, setRes] = useState<CatalogResponse | null>(null);
  const [items, setItems] = useState<CatalogItem[]>([]);
  const [error, setError] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [removing, setRemoving] = useState<CatalogItem | null>(null);
  // Whether the source filter is unfolded. It is shown anyway while a source is
  // chosen: folding away a filter that still applies leaves a short list and
  // nothing on screen saying why.
  const [filtersOpen, setFiltersOpen] = useState(false);
  const activeProjectId = useStoreSelector((st) => st.activeProjectId);
  // The top of the panel's scroll, so stepping between levels starts each at
  // its head rather than wherever the last one was scrolled to.
  const head = useRef<HTMLDivElement>(null);
  // Bumped after a removal so the effect below refetches: what is in the catalog
  // changed, and the counts and facets with it.
  const [reloads, setReloads] = useState(0);
  // How each origin is spelled, from the registry that decides. Asked once —
  // which origins a build has does not change while it runs. Empty until it
  // answers, and empty if it never does: a row without its origin label is a
  // row missing a few words, while a row labelled from a guess is wrong.
  const [originLabels, setOriginLabels] = useState<Record<string, string>>({});
  const app = useApp();
  // Guards a stale page-1 response from clobbering a newer one (or appended pages).
  const fetchSeq = useRef(0);
  // The query the visible items were fetched with. Load-more pages from this
  // (not live filter state), so a filter change with a base fetch still in
  // flight can never mix result sets at a bogus offset.
  const applied = useRef<CatalogQuery | null>(null);

  useEffect(() => {
    let live = true;
    fetchCatalogOrigins().then(
      (r) => {
        if (!live) return;
        setOriginLabels(Object.fromEntries(r.origins.map((o) => [o.key, o.label])));
      },
      // Left alone rather than retried or surfaced. The listing itself reports
      // its own failure; this one costs a label on some rows, and a second
      // error message about it would be the louder of the two problems.
      () => {},
    );
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    const seq = ++fetchSeq.current;
    const args: CatalogQuery = {
      ...(q ? { q } : {}),
      ...(domain !== null ? { domain } : {}),
      ...(category !== null ? { category } : {}),
      ...(source !== null ? { source } : {}),
      limit: PAGE_SIZE,
    };
    // Debounce keystrokes; filter clicks and first load fetch immediately.
    const t = window.setTimeout(
      () => {
        fetchCatalog(args)
          .then((r) => {
            if (fetchSeq.current !== seq) return;
            applied.current = args;
            setRes(r);
            setItems(r.items);
            setError(false);
          })
          .catch(() => fetchSeq.current === seq && setError(true));
      },
      q ? SEARCH_DEBOUNCE_MS : 0,
    );
    return () => window.clearTimeout(t);
  }, [q, domain, category, source, reloads]);

  async function loadMore() {
    const seq = fetchSeq.current;
    const base = applied.current;
    if (base === null) return; // nothing shown yet
    setLoadingMore(true);
    try {
      const r = await fetchCatalog({ ...base, offset: items.length });
      // Discard if filters changed or a newer page-1 landed mid-flight.
      if (fetchSeq.current !== seq || applied.current !== base) return;
      setRes(r);
      setItems((prev) => [...prev, ...r.items]);
    } catch {
      setError(true);
    } finally {
      setLoadingMore(false);
    }
  }

  function pickDomain(key: string | null) {
    setDomain(key);
    setCategory(null); // categories are scoped to the active domain
    const body = head.current?.closest(".panel-body");
    if (body) body.scrollTop = 0;
  }

  const counted = !q && source === null;
  const domainLabels = Object.fromEntries((res?.domains ?? []).map((d) => [d.key, d.label]));
  const inDomain = domain !== null ? (res?.domains.find((d) => d.key === domain) ?? null) : null;
  // Rows from every domain say which one they are in; only on the landing do
  // they mix, and only when there is more than one domain to tell apart.
  const mixed = domain === null && (res?.domains.length ?? 0) > 1;
  const showSources = (res?.sources.length ?? 0) > 1;
  const catalogSize = (res?.domains ?? []).reduce((n, d) => n + (d.count ?? 0), 0);
  // Largest first: where most of the catalog is, is where most browsing starts.
  // The sort is stable, so domains of equal size keep the server's order.
  const domainsBySize = [...(res?.domains ?? [])].sort((a, b) => (b.count ?? 0) - (a.count ?? 0));

  let listing: ReactNode;
  if (error) {
    listing = <EmptyState>Couldn&apos;t load the catalog.</EmptyState>;
  } else if (res === null) {
    listing = <EmptyState>Loading…</EmptyState>;
  } else if (res.total === 0) {
    listing = (
      <EmptyState>
        {q || domain || category || source
          ? "No catalog items match your search."
          : "No catalog items yet."}
      </EmptyState>
    );
  } else {
    listing = (
      <>
        {res.details_unavailable && (
          // Every item is here, but their tags, categories and thumbnails are
          // not, so the filters look emptier than the catalog is. Saying so
          // beats letting a names-only listing pass for the whole thing.
          <p className="catalog-notice" role="status">
            Item details couldn&apos;t be read, so this list shows names only.
            Re-load the catalog to restore them.
          </p>
        )}
        <div className="item-rows">
          {items.map((it) => (
            <CatalogRow
              key={it.house_id}
              item={it}
              domainLabel={mixed ? (domainLabels[it.domain] ?? it.domain) : null}
              originLabels={originLabels}
              selected={it.project_id === activeProjectId}
              onRemove={() => setRemoving(it)}
            />
          ))}
        </div>
        <div className="browse-foot">
          <span className="catalog-count">
            {items.length} of {res.total}
          </span>
          {items.length < res.total && (
            <button
              className="browse-more"
              onClick={() => void loadMore()}
              disabled={loadingMore}
            >
              {loadingMore ? "Loading…" : "Load more"}
            </button>
          )}
        </div>
      </>
    );
  }

  return (
    <Panel title="Catalog" className="catalog-panel">
      <div className="browse-head" ref={head}>
        {domain !== null && (
          <>
            <button className="browse-back" onClick={() => pickDomain(null)}>
              <span aria-hidden>‹</span> All domains
            </button>
            <div>
              <h3 className="browse-title">{inDomain?.label ?? domain}</h3>
              {counted && inDomain?.count !== undefined && (
                <p className="browse-sub">
                  {inDomain.count} item{inDomain.count === 1 ? "" : "s"}
                </p>
              )}
            </div>
          </>
        )}
        <div className="browse-search">
          <TextInput
            type="search"
            aria-label="Search catalog"
            placeholder={
              inDomain
                ? `Search in ${inDomain.label}`
                : catalogSize > 0
                  ? `Search ${catalogSize} items`
                  : "Search catalog…"
            }
            value={q}
            onChange={(e) => setQ(e.target.value)}
          />
          {showSources && (
            <IconButton
              label="Filter by source"
              aria-expanded={filtersOpen || source !== null}
              className={source !== null ? "on" : ""}
              onClick={() => setFiltersOpen((open) => !open)}
            >
              <SlidersIcon />
            </IconButton>
          )}
        </div>
        {/* Same rule as the domain list, and for the same reason: with one kind
            of origin in the catalog the filter narrows nothing, and most
            catalogs have one. */}
        {res && showSources && (filtersOpen || source !== null) && (
          <Chips facets={res.sources} active={source} allLabel="All sources" onPick={setSource} />
        )}
        {res && domain !== null && res.categories.length > 0 && (
          <Chips
            facets={q ? uncounted(res.categories) : res.categories}
            active={category}
            allLabel="All categories"
            collapseAfter={CATEGORIES_SHOWN}
            onPick={setCategory}
          />
        )}
      </div>

      {res && domain === null && res.domains.length > 1 && (
        <FacetList
          label="Browse by domain"
          facets={counted ? domainsBySize : uncounted(domainsBySize)}
          icon={(f) => domainIcon(f.key)}
          onPick={pickDomain}
        />
      )}
      {domain === null && res !== null && res.total > 0 && !error && (
        <h3 className="browse-heading browse-heading-rows">
          {q || source !== null ? "Matching items" : "All items"}
        </h3>
      )}
      {listing}

      <ConfirmDialog
        open={removing !== null}
        title={removing?.files_missing ? "Clear leftover record?" : "Remove catalog item?"}
        // What is being given up differs: one still has its files here, the
        // other has only the record left. Saying the files will be removed
        // would promise something that already happened, and would leave the
        // reason this item cannot simply be reloaded unsaid.
        message={
          removing?.files_missing
            ? `"${removing.name}" has no files left on this machine, so only its ` +
              "record is removed. Clearing it lets you receive the same package again."
            : removing
              ? `"${removing.name}" and its files will be removed from this machine. ` +
                "You can receive the same package again afterwards."
              : ""
        }
        confirmLabel="Remove"
        onConfirm={() => {
          if (removing) {
            void app
              .removeCatalogItem(removing.house_id, removing.project_id)
              .then(() => setReloads((n) => n + 1));
          }
          setRemoving(null);
        }}
        onClose={() => setRemoving(null)}
      />
    </Panel>
  );
}
