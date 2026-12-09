import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "../api";
import { renderWithProviders } from "../test/utils";
import { CatalogPanel } from "./CatalogPanel";

const item = (over: Partial<api.CatalogItem>): api.CatalogItem => ({
  house_id: "x",
  name: "X",
  project_id: 1,
  current_version_id: 10,
  steps: 3,
  domain: "house",
  category: null,
  tags: [],
  description: null,
  thumbnail_url: null,
  removable: false,
  files_missing: false,
  source: "local",
  ...over,
});

const ITEMS: api.CatalogItem[] = [
  item({
    house_id: "house-1", name: "House One", project_id: 11,
    current_version_id: 100, steps: 16, category: "bungalow",
    tags: ["garage"], description: "Cosy bungalow.",
    thumbnail_url: "/versions/100/artifacts/thumbnail",
  }),
  item({
    house_id: "flanged-shaft", name: "Flanged Shaft", project_id: 21,
    current_version_id: 200, steps: 4, domain: "mechanical",
    removable: true, source: "depot",
  }),
];

const RESPONSE: api.CatalogResponse = {
  groups: [],
  items: ITEMS,
  total: 2,
  limit: 24,
  offset: 0,
  domains: [
    { key: "house", label: "House", count: 1 },
    { key: "mechanical", label: "Mechanical", count: 1 },
  ],
  categories: [{ key: "bungalow", label: "bungalow", count: 1 }],
  sources: [
    { key: "local", label: "Local", count: 1 },
    { key: "depot", label: "Depot", count: 1 },
  ],
};

vi.mock("../api", async (orig) => {
  const actual = await orig<typeof import("../api")>();
  return {
    ...actual,
    listVersions: vi.fn(async () => []),
    listMessages: vi.fn(async () => []),
    listProjects: vi.fn(async () => []),
    cloneProject: vi.fn(async (_pid: number, name?: string) => ({
      id: 999, name: name ?? "clone", created_at: "", updated_at: "", current_version_id: null,
    })),
    fetchCatalog: vi.fn(async () => RESPONSE),
    // How each origin is spelled comes from the server now, so a panel that is
    // not told cannot label a chip. Answered here with what this build ships
    // plus one an assembled build registers, which is what the app sees.
    fetchCatalogOrigins: vi.fn(async () => ({
      origins: [
        { key: "local", label: "Local" },
        { key: "depot", label: "Depot" },
        { key: "file", label: "File" },
      ],
    })),
    removeCatalogItem: vi.fn(async () => {}),
  };
});

const RECEIVED = item({
  house_id: "recv-1", name: "Received One", project_id: 31, removable: true,
});

const fetchCatalog = vi.mocked(api.fetchCatalog);

afterEach(() => {
  vi.clearAllMocks();
  // clearAllMocks drops recorded calls but keeps implementations, so a test that
  // narrowed the catalog would otherwise hand its response to the next one.
  fetchCatalog.mockResolvedValue(RESPONSE);
});

describe("CatalogPanel", () => {
  it("lists every item as a row, with its domain on the landing", async () => {
    renderWithProviders(<CatalogPanel />);
    const house = await screen.findByRole("button", { name: "House One" });
    expect(screen.getByRole("button", { name: "Flanged Shaft" })).toBeInTheDocument();
    // the baked thumbnail is shown; items without one get a placeholder
    const img = document.querySelector(".item-row .item-thumb img");
    expect(img).toHaveAttribute("src", expect.stringContaining("/versions/100/artifacts/thumbnail"));
    // Across every domain, a row says which one it is in.
    expect(house.closest(".item-row")).toHaveTextContent("House · bungalow · 16 steps");
  });

  it("lists the domains with their counts as the place to start", async () => {
    renderWithProviders(<CatalogPanel />);
    const list = await screen.findByRole("list", { name: "Browse by domain" });
    expect(within(list).getByRole("button", { name: "House (1)" })).toBeInTheDocument();
    expect(within(list).getByRole("button", { name: "Mechanical (1)" })).toBeInTheDocument();
  });

  it("lists the domains that hold the most first", async () => {
    fetchCatalog.mockResolvedValue({
      ...RESPONSE,
      domains: [
        { key: "house", label: "House", count: 1 },
        { key: "mechanical", label: "Mechanical", count: 18 },
      ],
    });
    renderWithProviders(<CatalogPanel />);
    const list = await screen.findByRole("list", { name: "Browse by domain" });
    expect(within(list).getAllByRole("button").map((b) => b.textContent)).toEqual([
      "Mechanical18",
      "House1",
    ]);
  });

  it("keeps the category chips for inside a domain, off the landing", async () => {
    // Every category of every domain above the list is the wall of chips that
    // pushed the items off the first screen.
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("list", { name: "Browse by domain" });
    expect(screen.queryByRole("group", { name: "All categories" })).toBeNull();
  });

  it("offers no domain list when the catalog holds one domain", async () => {
    // A list with one row in it narrows nothing.
    fetchCatalog.mockResolvedValue({
      ...RESPONSE,
      domains: [{ key: "house", label: "House", count: 2 }],
    });
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    expect(screen.queryByRole("list", { name: "Browse by domain" })).toBeNull();
  });

  it("steps into a domain: fetches it and shows its categories with counts", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Mechanical (1)" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.objectContaining({ domain: "mechanical" }),
      ),
    );
    expect(await screen.findByRole("heading", { name: "Mechanical" })).toBeInTheDocument();
    const chips = screen.getByRole("group", { name: "All categories" });
    expect(within(chips).getByRole("button", { name: "bungalow (1)" })).toBeInTheDocument();
    // Inside a domain the domain list has done its job.
    expect(screen.queryByRole("list", { name: "Browse by domain" })).toBeNull();
  });

  it("leaves the domain off a row inside it, where every row would say the same", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    await screen.findByRole("heading", { name: "House" });
    const row = screen.getByRole("button", { name: "House One" }).closest(".item-row");
    expect(row).toHaveTextContent("bungalow · 16 steps");
    expect(row).not.toHaveTextContent("House ·");
  });

  it("goes back to every domain, dropping the domain and its category", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    fireEvent.click(await screen.findByRole("button", { name: "bungalow (1)" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.objectContaining({ domain: "house", category: "bungalow" }),
      ),
    );

    fireEvent.click(screen.getByRole("button", { name: "All domains" }));

    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.not.objectContaining({ domain: expect.anything() }),
      ),
    );
    expect(fetchCatalog).toHaveBeenLastCalledWith(
      expect.not.objectContaining({ category: expect.anything() }),
    );
    expect(await screen.findByRole("list", { name: "Browse by domain" })).toBeInTheDocument();
  });

  it("hides the domain counts while searching, since they count the whole catalog", async () => {
    // The counts ignore the search text, so beside a search they would promise
    // items the search has already ruled out.
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House (1)" });
    fireEvent.change(screen.getByRole("searchbox", { name: "Search catalog" }), {
      target: { value: "shaft" },
    });
    expect(await screen.findByRole("button", { name: "House" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "House (1)" })).toBeNull();
  });

  it("hides the category counts while searching inside a domain", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    await screen.findByRole("button", { name: "bungalow (1)" });
    fireEvent.change(screen.getByRole("searchbox", { name: "Search catalog" }), {
      target: { value: "cosy" },
    });
    expect(await screen.findByRole("button", { name: "bungalow" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "bungalow (1)" })).toBeNull();
  });

  it("hides the domain counts while narrowed by source, which they do not follow", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Filter by source" }));
    fireEvent.click(screen.getByRole("button", { name: "Depot (1)" }));
    expect(await screen.findByRole("button", { name: "Mechanical" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Mechanical (1)" })).toBeNull();
  });

  it("draws a domain from its own answer, not from the level it came from", async () => {
    // Until the domain's answer lands, what is on screen is the landing's: its
    // rows are other domains' items and its chips are every domain's
    // categories. Picking one of those chips would narrow the domain to a
    // category it does not have.
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    fetchCatalog.mockReturnValueOnce(new Promise(() => {}));

    fireEvent.click(screen.getByRole("button", { name: "Mechanical (1)" }));

    expect(await screen.findByRole("heading", { name: "Mechanical" })).toBeInTheDocument();
    expect(screen.queryByRole("group", { name: "All categories" })).toBeNull();
    expect(screen.queryByRole("button", { name: "House One" })).toBeNull();
    expect(screen.getByText("Loading…")).toBeInTheDocument();
  });

  it("draws the landing from its own answer when stepping back out", async () => {
    // The domain's rows under "All items" would say the catalog is that domain.
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    await screen.findByRole("heading", { name: "House" });
    fetchCatalog.mockReturnValueOnce(new Promise(() => {}));

    fireEvent.click(screen.getByRole("button", { name: "All domains" }));

    expect(await screen.findByText("Loading…")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "All items" })).toBeNull();
  });

  it("puts focus on the domain's heading when stepping in", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));

    expect(await screen.findByRole("heading", { name: "House" })).toHaveFocus();
  });

  it("puts focus back on the domain's row when stepping out", async () => {
    // The button pressed is gone once pressed; left alone, focus would fall to
    // the top of the document and a keyboard would start over.
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    await screen.findByRole("heading", { name: "House" });

    fireEvent.click(screen.getByRole("button", { name: "All domains" }));

    expect(await screen.findByRole("button", { name: "House (1)" })).toHaveFocus();
  });

  it("goes back to every domain when the one open has emptied", async () => {
    // Its last item removed, the domain is no longer in the catalog at all, and
    // staying would leave a heading over nothing.
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Mechanical (1)" }));
    await screen.findByRole("heading", { name: "Mechanical" });
    fetchCatalog.mockResolvedValue({
      ...RESPONSE,
      items: [ITEMS[0]],
      total: 1,
      domains: [{ key: "house", label: "House", count: 1 }],
    });

    fireEvent.change(screen.getByRole("searchbox", { name: "Search catalog" }), {
      target: { value: "x" },
    });

    // On the landing again: nothing left to step back out of.
    await waitFor(() => expect(screen.queryByRole("button", { name: "All domains" })).toBeNull());
  });

  it("hides a domain's size while a category narrows it", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    expect(await screen.findByText("1 item")).toBeInTheDocument();

    fireEvent.click(await screen.findByRole("button", { name: "bungalow (1)" }));

    await waitFor(() => expect(screen.queryByText("1 item")).toBeNull());
  });

  it("says how many it searches only while that number is the list's", async () => {
    renderWithProviders(<CatalogPanel />);
    const box = await screen.findByRole("searchbox", { name: "Search catalog" });
    await waitFor(() => expect(box).toHaveAttribute("placeholder", "Search 2 items"));

    fireEvent.click(screen.getByRole("button", { name: "Filter by source" }));
    fireEvent.click(screen.getByRole("button", { name: "Depot (1)" }));

    await waitFor(() => expect(box).toHaveAttribute("placeholder", "Search catalog…"));
  });

  it("says one item, not one items", async () => {
    fetchCatalog.mockResolvedValue({
      ...RESPONSE,
      items: [ITEMS[0]],
      total: 1,
      domains: [{ key: "house", label: "House", count: 1 }],
    });
    renderWithProviders(<CatalogPanel />);
    const box = await screen.findByRole("searchbox", { name: "Search catalog" });

    await waitFor(() => expect(box).toHaveAttribute("placeholder", "Search 1 item"));
  });

  it("marks the row of the item that is open", async () => {
    renderWithProviders(<CatalogPanel />, { activeProjectId: 21 });
    expect(await screen.findByRole("button", { name: "Flanged Shaft" })).toHaveAttribute(
      "aria-current",
      "true",
    );
    expect(screen.getByRole("button", { name: "House One" })).not.toHaveAttribute("aria-current");
  });

  it("says so when the listing is names only", async () => {
    // A catalog whose item details could not be read still lists its items, so
    // without this the user sees a stripped catalog and no reason for it.
    fetchCatalog.mockResolvedValueOnce({ ...RESPONSE, details_unavailable: true });
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    expect(await screen.findByRole("status")).toHaveTextContent(/names only/i);
  });

  it("shows no such notice for an ordinary catalog", async () => {
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
  });

  it("searches with the query box", async () => {
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    fireEvent.change(screen.getByRole("searchbox", { name: "Search catalog" }), {
      target: { value: "zil" },
    });
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(expect.objectContaining({ q: "zil" })),
    );
  });

  it("narrows a domain by category with the chips", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    fireEvent.click(await screen.findByRole("button", { name: "bungalow (1)" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.objectContaining({ domain: "house", category: "bungalow" }),
      ),
    );
  });

  it("filters by where an item came from, behind the filter button", async () => {
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    expect(screen.queryByRole("group", { name: "All sources" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Filter by source" }));
    fireEvent.click(screen.getByRole("button", { name: "Depot (1)" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(expect.objectContaining({ source: "depot" })),
    );
    fireEvent.click(screen.getByRole("button", { name: /All sources/ }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.not.objectContaining({ source: expect.anything() }),
      ),
    );
  });

  it("takes the counts off the source chips wherever they would be wrong", async () => {
    // The server counts sources over the whole catalog, whatever is searched or
    // chosen, so inside a domain "Depot 1" would promise an item the domain may
    // not hold.
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    await screen.findByRole("heading", { name: "House" });

    fireEvent.click(screen.getByRole("button", { name: "Filter by source" }));

    expect(screen.getByRole("button", { name: "Depot" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Depot (1)" })).toBeNull();
  });

  it("keeps a chosen source in view and clearable after its last item goes", async () => {
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Filter by source" }));
    fetchCatalog.mockResolvedValue({
      ...RESPONSE,
      items: [],
      total: 0,
      sources: [{ key: "local", label: "Local", count: 1 }],
    });
    fireEvent.click(screen.getByRole("button", { name: "Depot (1)" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(expect.objectContaining({ source: "depot" })),
    );

    expect(await screen.findByRole("group", { name: "All sources" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "All sources" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.not.objectContaining({ source: expect.anything() }),
      ),
    );
  });

  it("clears a chosen source from the filter button", async () => {
    // With a source chosen its chips stay in view, so the button has nothing
    // left to fold; it takes the filter off instead.
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Filter by source" }));
    fireEvent.click(screen.getByRole("button", { name: "Depot (1)" }));

    fireEvent.click(await screen.findByRole("button", { name: "Clear the source filter" }));

    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.not.objectContaining({ source: expect.anything() }),
      ),
    );
    expect(screen.queryByRole("group", { name: "All sources" })).toBeNull();
  });

  it("offers no source filter when everything came from the same place", async () => {
    // A row with one chip in it filters nothing. The domain list already works
    // this way; the alternative is a control that is always there and never
    // does anything, on the catalog most people have.
    fetchCatalog.mockResolvedValueOnce({
      ...RESPONSE,
      sources: [{ key: "local", label: "Local", count: 2 }],
    });
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    expect(screen.queryByRole("button", { name: "Filter by source" })).toBeNull();
  });

  it("marks the row of an item that arrived from a registered origin", async () => {
    renderWithProviders(<CatalogPanel />);
    const card = (await screen.findByRole("button", { name: "Flanged Shaft" })).closest(
      ".item-row",
    );
    expect(card).toHaveTextContent("Depot");
    // Kept whole however narrow the rail: it is the part worth noticing.
    expect(screen.getByText(/Depot/).closest(".item-row-marks")).not.toBeNull();
    // Where most items came from is not worth saying on every row.
    const local = screen.getByRole("button", { name: "House One" }).closest(".item-row");
    expect(local).not.toHaveTextContent("Local");
  });

  it("spells an origin this file has never heard of, because the server does", async () => {
    // The point of the whole change, from the panel's side. Nothing here knows
    // what a `depot` is — the label comes from the registry along with the key,
    // so a build that ships another way of arriving is spelled correctly without
    // this tree being edited. A table in here would have rendered no chip at all.
    vi.mocked(api.fetchCatalogOrigins).mockResolvedValueOnce({
      origins: [
        { key: "local", label: "Local" },
        { key: "depot", label: "The Depot" },
      ],
    });
    fetchCatalog.mockResolvedValueOnce({
      ...RESPONSE,
      items: [item({ house_id: "d-1", name: "From A Depot", project_id: 41, source: "depot" })],
      total: 1,
      sources: [{ key: "depot", label: "The Depot", count: 1 }],
    });
    renderWithProviders(<CatalogPanel />);
    const card = (await screen.findByRole("button", { name: "From A Depot" })).closest(
      ".item-row",
    );
    expect(card).toHaveTextContent("The Depot");
  });

  it("says nothing rather than guessing when the origins could not be read", async () => {
    // A card missing one line is a card missing one line. A card labelled from
    // a table this file kept for the purpose would be a card that is wrong the
    // first time a build adds an arrival.
    vi.mocked(api.fetchCatalogOrigins).mockRejectedValueOnce(new Error("offline"));
    renderWithProviders(<CatalogPanel />);
    const card = (await screen.findByRole("button", { name: "Flanged Shaft" })).closest(
      ".item-row",
    );
    expect(card).not.toHaveTextContent("Depot");
    // And the listing itself is unaffected — this failure is not that one.
    expect(screen.getByRole("button", { name: "House One" })).toBeInTheDocument();
  });

  it("opens a project when a row is clicked", async () => {
    const { store } = renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "House One" }));
    expect(store.get().activeProjectId).toBe(11);
  });

  it("customizes an item: clones it into an editable copy and opens it (#22)", async () => {
    const { store } = renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Customize House One" }));
    await waitFor(() =>
      expect(api.cloneProject).toHaveBeenCalledWith(11, "House One (copy)"),
    );
    await waitFor(() => expect(store.get().activeProjectId).toBe(999));
  });

  it("pages with Load more, appending the next page", async () => {
    fetchCatalog.mockResolvedValueOnce({ ...RESPONSE, items: [ITEMS[0]], total: 3 });
    fetchCatalog.mockResolvedValueOnce({
      ...RESPONSE, items: [ITEMS[1]], total: 3, offset: 1,
    });
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    expect(screen.getByText(/1 of 3/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Load more" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(expect.objectContaining({ offset: 1 })),
    );
    // both pages are now shown together
    expect(await screen.findByRole("button", { name: "Flanged Shaft" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "House One" })).toBeInTheDocument();
  });

  it("pages from the query on screen, not from a search still being typed", async () => {
    fetchCatalog.mockResolvedValueOnce({ ...RESPONSE, items: [ITEMS[0]], total: 3 });
    fetchCatalog.mockResolvedValueOnce({ ...RESPONSE, items: [ITEMS[1]], total: 3, offset: 1 });
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });

    // Typed, and not yet asked for: the search waits for the typing to stop.
    fireEvent.change(screen.getByRole("searchbox", { name: "Search catalog" }), {
      target: { value: "zil" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Load more" }));

    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenCalledWith(expect.objectContaining({ offset: 1 })),
    );
    expect(fetchCatalog).not.toHaveBeenCalledWith(expect.objectContaining({ q: "zil", offset: 1 }));
  });

  it("pages inside a domain with that domain", async () => {
    renderWithProviders(<CatalogPanel />);
    fetchCatalog.mockResolvedValue({ ...RESPONSE, items: [ITEMS[0]], total: 3 });
    fireEvent.click(await screen.findByRole("button", { name: "House (1)" }));
    await screen.findByRole("heading", { name: "House" });
    fetchCatalog.mockResolvedValueOnce({ ...RESPONSE, items: [ITEMS[1]], total: 3, offset: 1 });
    fireEvent.click(await screen.findByRole("button", { name: "Load more" }));
    await waitFor(() =>
      expect(fetchCatalog).toHaveBeenLastCalledWith(
        expect.objectContaining({ domain: "house", offset: 1 }),
      ),
    );
  });

  it("marks an unverified preview and offers no copy of it, while still offering its removal", async () => {
    const OLD = { ...RECEIVED, house_id: "old-1", name: "Old Kit", unverified: true };
    fetchCatalog.mockResolvedValue({ ...RESPONSE, items: [ITEMS[0], OLD] });
    renderWithProviders(<CatalogPanel />);

    const card = (await screen.findByRole("button", { name: "Old Kit" })).closest(".item-row");
    expect(card).toHaveTextContent("Unverified");
    expect(screen.getByText(/Unverified/).closest(".item-row-marks")).not.toBeNull();
    expect(screen.queryByRole("button", { name: "Customize Old Kit" })).toBeNull();
    expect(screen.getByRole("button", { name: "Remove Old Kit" })).toBeInTheDocument();
    const verified = screen.getByRole("button", { name: "House One" }).closest(".item-row");
    expect(verified).not.toHaveTextContent("Unverified");
    expect(screen.getByRole("button", { name: "Customize House One" })).toBeInTheDocument();
  });

  it("offers Remove only on an item that arrived here", async () => {
    // A bundled item ships with the app on a read-only mount — the server would
    // refuse it, so the control is not offered in the first place.
    fetchCatalog.mockResolvedValue({ ...RESPONSE, items: [ITEMS[0], RECEIVED] });
    renderWithProviders(<CatalogPanel />);

    expect(await screen.findByRole("button", { name: "Remove Received One" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Remove House One" })).toBeNull();
  });

  it("offers Remove on a record whose files are gone, and says what it takes", async () => {
    // The one removal the app had no way to reach. Its files are already gone,
    // so promising to remove them would describe something that has happened —
    // and the record is what stands between its owner and receiving it again.
    fetchCatalog.mockResolvedValue({
      ...RESPONSE,
      items: [item({ house_id: "recv-1", name: "Received One", project_id: 31,
        removable: true, files_missing: true, source: null })],
      total: 1,
    });
    renderWithProviders(<CatalogPanel />);
    // Named for what it takes: "Remove" in front of an item whose files are
    // already gone describes the wrong act, and the label is the whole of what
    // a screen reader is given.
    const button = await screen.findByRole("button", {
      name: "Clear leftover record for Received One",
    });
    expect(screen.queryByRole("button", { name: "Remove Received One" })).toBeNull();
    fireEvent.click(button);

    expect(screen.getByRole("heading", { name: "Clear leftover record?" })).toBeInTheDocument();
    expect(screen.getByText(/no files left on this machine/)).toBeInTheDocument();
    expect(screen.queryByText(/and its files will be removed/)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Remove" }));
    await waitFor(() => expect(api.removeCatalogItem).toHaveBeenCalledWith("recv-1"));
  });

  it("keeps the received-item wording for one whose files are still here", async () => {
    // The other side of the same branch: with both cases behind one button, a
    // collapsed ternary would tell somebody their files are about to go when
    // they are already gone, or the reverse.
    fetchCatalog.mockResolvedValue({ ...RESPONSE, items: [RECEIVED], total: 1 });
    renderWithProviders(<CatalogPanel />);
    const button = await screen.findByRole("button", { name: "Remove Received One" });
    fireEvent.click(button);

    expect(screen.getByRole("heading", { name: "Remove catalog item?" })).toBeInTheDocument();
    expect(screen.getByText(/and its files will be removed/)).toBeInTheDocument();
  });

  it("removes a received item once confirmed, then refetches the list", async () => {
    fetchCatalog.mockResolvedValue({ ...RESPONSE, items: [RECEIVED], total: 1 });
    renderWithProviders(<CatalogPanel />);
    fireEvent.click(await screen.findByRole("button", { name: "Remove Received One" }));

    // Removal takes the files with it, so it asks first — as deleting a project does.
    expect(api.removeCatalogItem).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));

    await waitFor(() => expect(api.removeCatalogItem).toHaveBeenCalledWith("recv-1"));
    await waitFor(() => expect(fetchCatalog).toHaveBeenCalledTimes(2));
  });

  it("stops showing the removed item — the selection and its transcript both go", async () => {
    // ChatPanel renders `messages` whether or not a project is selected, so
    // leaving them would show the removed item's chat under an empty workspace.
    fetchCatalog.mockResolvedValue({ ...RESPONSE, items: [RECEIVED], total: 1 });
    const { store } = renderWithProviders(<CatalogPanel />, {
      activeProjectId: 31,
      chatPending: "make it taller",
      messages: [
        {
          id: 1, seq: 1, role: "user", content: "make it taller", status: "ok",
          error: null, version_id: null, created_at: "", blocks: [],
        },
      ],
    });
    fireEvent.click(await screen.findByRole("button", { name: "Remove Received One" }));
    fireEvent.click(screen.getByRole("button", { name: "Remove" }));

    await waitFor(() => expect(store.get().activeProjectId).toBeNull());
    expect(store.get().messages).toEqual([]);
    expect(store.get().chatPending).toBeNull();
  });

  it("shows an empty state when a search matches nothing", async () => {
    renderWithProviders(<CatalogPanel />);
    await screen.findByRole("button", { name: "House One" });
    fetchCatalog.mockResolvedValue({ ...RESPONSE, items: [], total: 0, categories: [] });
    fireEvent.change(screen.getByRole("searchbox", { name: "Search catalog" }), {
      target: { value: "no such thing" },
    });
    expect(await screen.findByText(/No catalog items match/)).toBeInTheDocument();
  });
});
