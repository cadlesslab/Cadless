import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { drawnUrl, type PartRef, type Version } from "../api";
import type { PartTreeNode } from "../viewport/partTree";
import { viewportStore } from "../viewport/viewportStore";
import { PART_ROW_PX, PartList } from "./PartList";

const NAMES = ["chassis", "shell", "wheel_fl"];

function version(): Version {
  const parts: PartRef[] = NAMES.map((name, index) => ({
    index,
    name,
    path: [],
    color: name.startsWith("wheel") ? [1, 0, 0, 1] : null,
  }));
  return {
    id: 5,
    artifacts: NAMES.map((_, part) => ({ kind: "glb", bytes: 1, part })),
    parts,
  } as Version;
}

/** `nodes` published as read from this version's whole-assembly file. */
function publish(nodes: PartTreeNode[]) {
  viewportStore.setPartTree({ url: drawnUrl({ id: 5 }, "assembly_glb"), nodes });
}

afterEach(() => {
  // Unmounted first, so resetting the store re-renders nothing.
  cleanup();
  viewportStore.resetParts();
  viewportStore.clearPreview();
  viewportStore.setPartTree(null);
});

describe("PartList", () => {
  it("shows every part by name, with its colour", () => {
    render(<PartList version={version()} />);
    expect(screen.getAllByRole("checkbox").map((c) => c.closest("label")!.textContent)).toEqual(NAMES);
    const swatches = screen.getAllByTestId("part-swatch");
    expect(swatches[2]).toHaveStyle({ background: "rgba(255, 0, 0, 1)" });
    expect(swatches[0]).toHaveAttribute("title", "No colour set");
  });

  it("hides a part when it is unticked, and shows it again", () => {
    render(<PartList version={version()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "shell" }));
    expect(viewportStore.get().hiddenParts).toEqual([1]);
    expect(screen.getByRole("checkbox", { name: "shell" })).not.toBeChecked();

    fireEvent.click(screen.getByRole("button", { name: "Show all" }));
    expect(viewportStore.get().hiddenParts).toEqual([]);
  });

  it("picks out the part pointed at, and lets go of it", () => {
    render(<PartList version={version()} />);
    const row = screen.getByRole("checkbox", { name: "wheel_fl" }).closest("label")!;
    fireEvent.mouseEnter(row);
    expect(viewportStore.get().highlightedParts).toEqual([2]);
    fireEvent.mouseLeave(row);
    expect(viewportStore.get().highlightedParts).toEqual([]);
  });

  it("lets go of the part picked out when it goes away", () => {
    const { unmount } = render(<PartList version={version()} />);
    fireEvent.mouseEnter(screen.getByRole("checkbox", { name: "shell" }).closest("label")!);
    unmount();
    expect(viewportStore.get().highlightedParts).toEqual([]);
  });

  it("offers nothing to change while something else is on screen", () => {
    viewportStore.showPreview({ url: "/depot/a", title: "Bracket" });
    render(<PartList version={version()} />);
    expect(screen.getByRole("checkbox", { name: "shell" })).toBeDisabled();
  });

  it("offers nothing to change while a catalogue says it has no mesh", () => {
    viewportStore.showPreview({ url: null, title: "Bracket", note: "no mesh" });
    render(<PartList version={version()} />);
    expect(screen.getByRole("checkbox", { name: "shell" })).toBeDisabled();
  });

  it("shows every part again when it goes away", () => {
    const { unmount } = render(<PartList version={version()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "shell" }));
    unmount();
    expect(viewportStore.get().hiddenParts).toEqual([]);
  });

  it("picks out nothing while something else is on screen", () => {
    viewportStore.showPreview({ url: "/depot/a", title: "Bracket" });
    render(<PartList version={version()} />);
    fireEvent.mouseEnter(screen.getByRole("checkbox", { name: "shell" }).closest("label")!);
    expect(viewportStore.get().highlightedParts).toEqual([]);
  });

  it("marks the row of the part picked in the viewport", () => {
    render(<PartList version={version()} />);
    act(() => viewportStore.selectPart(1));
    const rows = screen.getAllByRole("checkbox").map((c) => c.closest("label")!);
    expect(rows.map((row) => row.classList.contains("selected"))).toEqual([false, true, false]);
  });

  it("scrolls the row of the part picked in the viewport into view", () => {
    const scrolled = vi.fn();
    Element.prototype.scrollIntoView = scrolled;
    try {
      render(<PartList version={version()} />);
      act(() => viewportStore.selectPart(2));
      expect(scrolled.mock.contexts).toEqual([screen.getByRole("checkbox", { name: "wheel_fl" }).closest("label")]);
    } finally {
      delete (Element.prototype as { scrollIntoView?: unknown }).scrollIntoView;
    }
  });

  it("lists nothing for a model printed whole", () => {
    const whole = { ...version(), artifacts: [{ kind: "glb", bytes: 1, part: 0 }] } as Version;
    const { container } = render(<PartList version={whole} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("PartList drawn from a file that groups its parts", () => {
  // chassis, and a body group holding shell and wheel_fl.
  const TREE: PartTreeNode[] = [
    { name: "chassis", parts: [0], children: [] },
    {
      name: "body",
      parts: [1, 2],
      children: [
        { name: "shell", parts: [1], children: [] },
        { name: "wheel_fl", parts: [2], children: [] },
      ],
    },
  ];

  it("lists the parts inside their group", () => {
    publish(TREE);
    render(<PartList version={version()} />);
    const body = screen.getByRole("checkbox", { name: "body" }).closest("li")!;
    expect(within(body).getAllByRole("checkbox").map((c) => c.closest("label")!.textContent)).toEqual([
      "body",
      "shell",
      "wheel_fl",
    ]);
  });

  it("hides every part of a group when its row is unticked, and shows them again", () => {
    publish(TREE);
    render(<PartList version={version()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "body" }));
    expect(viewportStore.get().hiddenParts).toEqual([1, 2]);
    fireEvent.click(screen.getByRole("checkbox", { name: "body" }));
    expect(viewportStore.get().hiddenParts).toEqual([]);
  });

  it("shows a group with some of its parts hidden as neither ticked nor unticked", () => {
    publish(TREE);
    render(<PartList version={version()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "shell" }));
    expect((screen.getByRole("checkbox", { name: "body" }) as HTMLInputElement).indeterminate).toBe(true);
  });

  it("shows every part of a group when its half-ticked row is ticked", () => {
    // As a browser ticks an indeterminate box: everything below it shown.
    publish(TREE);
    render(<PartList version={version()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "shell" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "body" }));
    expect(viewportStore.get().hiddenParts).toEqual([]);
  });

  it("picks out every part of a group pointed at", () => {
    publish(TREE);
    render(<PartList version={version()} />);
    const row = screen.getByRole("checkbox", { name: "body" }).closest("label")!;
    fireEvent.mouseEnter(row);
    expect(viewportStore.get().highlightedParts).toEqual([1, 2]);
    fireEvent.mouseLeave(row);
    expect(viewportStore.get().highlightedParts).toEqual([]);
  });

  it("lists parts drawn from one solid as one row of them all", () => {
    publish([
      { name: "chassis", parts: [0], children: [] },
      { name: "wheel", parts: [1, 2], children: [] },
    ]);
    render(<PartList version={version()} />);
    expect(screen.getByRole("checkbox", { name: "wheel × 2" })).toBeChecked();
    fireEvent.click(screen.getByRole("checkbox", { name: "wheel × 2" }));
    expect(viewportStore.get().hiddenParts).toEqual([1, 2]);
  });

  it("marks the row of the part picked in the viewport, inside its group", () => {
    publish(TREE);
    render(<PartList version={version()} />);
    act(() => viewportStore.selectPart(2));
    expect(screen.getByRole("checkbox", { name: "wheel_fl" }).closest("label")).toHaveClass("selected");
    expect(screen.getByRole("checkbox", { name: "body" }).closest("label")).not.toHaveClass("selected");
  });

  it("keeps the flat list for a tree that does not list this version's parts", () => {
    publish([{ name: "other", parts: [0, 9], children: [{ name: "x", parts: [0, 9], children: [] }] }]);
    render(<PartList version={version()} />);
    expect(screen.queryByRole("checkbox", { name: "other" })).toBeNull();
    expect(screen.getAllByRole("checkbox")).toHaveLength(3);
  });

  it("lists an unverified preview's parts in the groups of the file drawn from its own route", () => {
    const preview = { ...version(), unverified: true };
    viewportStore.setPartTree({ url: drawnUrl(preview, "assembly_glb"), nodes: TREE });
    render(<PartList version={preview} />);
    expect(screen.getByRole("checkbox", { name: "body" })).toBeInTheDocument();
  });

  it("keeps the flat list while the file mounted is another version's", () => {
    // Numbered like this version's parts, and still not its tree.
    viewportStore.setPartTree({ url: drawnUrl({ id: 4 }, "assembly_glb"), nodes: TREE });
    render(<PartList version={version()} />);
    expect(screen.queryByRole("checkbox", { name: "body" })).toBeNull();
    expect(screen.getAllByRole("checkbox")).toHaveLength(3);
  });
});

/** A kit kept in solids alone: `count` parts placing `solids` solids in turn,
 * no part file, its parts sent beside its empty list of them. */
function kit(count: number, solids: number): Version {
  const at = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  return {
    id: 5,
    parts: [],
    parts_held: count,
    artifacts: Array.from({ length: solids }, (_, part) => ({ kind: "solid_glb", bytes: 1, part })),
    kept_parts: Array.from({ length: count }, (_, index) => ({
      index, name: `piece ${index % solids}`, path: [], color: null, solid: index % solids, location: at,
    })),
  } as unknown as Version;
}

describe("PartList, of a version kept in solids alone", () => {
  it("lists its parts, those placing one solid as one row with their count", () => {
    render(<PartList version={kit(5, 2)} />);

    expect(screen.getByText("Parts · 5")).toBeInTheDocument();
    expect(screen.getAllByRole("checkbox").map((c) => c.closest("label")!.textContent)).toEqual([
      "piece 0 × 3",
      "piece 1 × 2",
    ]);
  });

  it("hides and picks out every part a row stands for", () => {
    render(<PartList version={kit(5, 2)} />);

    fireEvent.click(screen.getByRole("checkbox", { name: "piece 1 × 2" }));

    expect(viewportStore.get().hiddenParts).toEqual([1, 3]);
  });

  it("holds only the rows in view of a kit of 517 parts, and the rest as it is scrolled", () => {
    render(<PartList version={kit(517, 270)} />);
    const list = screen.getByRole("region", { name: "Parts" }).querySelector("ul")!;

    expect(screen.getByText("Parts · 517")).toBeInTheDocument();
    expect(screen.getAllByRole("checkbox")).toHaveLength(60);
    expect(screen.queryByRole("checkbox", { name: "piece 200" })).not.toBeInTheDocument();
    // The height the room above and below is counted in is the rows' own.
    expect(list.style.getPropertyValue("--row-px")).toBe(`${PART_ROW_PX}px`);

    Object.defineProperty(list, "scrollTop", { value: 200 * 26, configurable: true });
    fireEvent.scroll(list);

    expect(screen.getAllByRole("checkbox")).toHaveLength(60);
    expect(screen.getByRole("checkbox", { name: "piece 200 × 2" })).toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "piece 0 × 2" })).not.toBeInTheDocument();
  });

  it("brings the row of a part picked in the viewport into the rows it holds", () => {
    render(<PartList version={kit(517, 270)} />);

    act(() => viewportStore.selectPart(240));

    expect(screen.getByRole("checkbox", { name: "piece 240 × 2" }).closest("label")).toHaveClass("selected");
  });

  it("says so where the parts could not be read", () => {
    render(<PartList version={{ ...kit(5, 2), kept_parts: undefined, kept_parts_unread: true }} />);

    expect(screen.getByRole("status")).toHaveTextContent("parts could not be read");
  });

  it("lists nothing in parts until the parts have been sent", () => {
    const { container } = render(<PartList version={{ ...kit(5, 2), kept_parts: undefined }} />);

    expect(container).toBeEmptyDOMElement();
  });
});
