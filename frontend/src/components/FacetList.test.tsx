import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { FacetList } from "./FacetList";

const DOMAINS = [
  { key: "mechanical", label: "Mechanical", count: 52 },
  { key: "furniture", label: "Furniture", count: 19 },
];

describe("FacetList", () => {
  it("lists each facet with its count under its label", () => {
    render(<FacetList label="Browse by domain" facets={DOMAINS} onPick={() => {}} />);

    const list = screen.getByRole("list", { name: "Browse by domain" });
    expect(within(list).getByRole("button", { name: "Mechanical (52)" })).toBeInTheDocument();
    expect(within(list).getByRole("button", { name: "Furniture (19)" })).toBeInTheDocument();
    expect(screen.getByText("Browse by domain")).toBeInTheDocument();
  });

  it("picks the facet's key, not its label", () => {
    const onPick = vi.fn();
    render(<FacetList label="Browse by domain" facets={DOMAINS} onPick={onPick} />);

    fireEvent.click(screen.getByRole("button", { name: "Furniture (19)" }));

    expect(onPick).toHaveBeenCalledWith("furniture");
  });

  it("leaves out a facet that holds nothing", () => {
    // A row that leads to an empty list is a dead end a person has to walk
    // into to discover; the count already says so before they do.
    render(
      <FacetList
        label="Browse by domain"
        facets={[...DOMAINS, { key: "kitchen", label: "Kitchen", count: 0 }]}
        onPick={() => {}}
      />,
    );

    expect(screen.queryByRole("button", { name: /Kitchen/ })).toBeNull();
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
  });

  it("names a row with its count apart from the label", () => {
    render(<FacetList label="Browse by domain" facets={DOMAINS} onPick={() => {}} />);

    expect(screen.getByText("Mechanical").closest("button")).toHaveAttribute(
      "aria-label",
      "Mechanical (52)",
    );
  });

  it("stays a list to a screen reader with its bullets styled away", () => {
    // Safari drops the list role from a list with no bullets, and the list's
    // name goes with it.
    render(<FacetList label="Browse by domain" facets={DOMAINS} onPick={() => {}} />);

    expect(document.querySelector(".facet-list ul")).toHaveAttribute("role", "list");
  });

  it("shows no number for a facet nobody counted", () => {
    render(
      <FacetList
        label="Browse by domain"
        facets={[{ key: "house", label: "House" }]}
        onPick={() => {}}
      />,
    );

    expect(screen.getByRole("button", { name: "House" })).toBeInTheDocument();
    expect(document.querySelector(".facet-count")).toBeNull();
  });

  it("draws the icon the caller gives each facet", () => {
    render(
      <FacetList
        label="Browse by domain"
        facets={DOMAINS}
        icon={(f) => <i data-testid={`icon-${f.key}`} />}
        onPick={() => {}}
      />,
    );

    expect(screen.getByTestId("icon-mechanical")).toBeInTheDocument();
    expect(screen.getByTestId("icon-furniture")).toBeInTheDocument();
  });
});
