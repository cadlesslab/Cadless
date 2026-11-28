import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import type { PartRef, Version } from "../api";
import { viewportStore } from "../viewport/viewportStore";
import { PartList } from "./PartList";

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

afterEach(() => {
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
    const row = screen.getByRole("checkbox", { name: "wheel_fl" }).closest("li")!;
    fireEvent.mouseEnter(row);
    expect(viewportStore.get().highlightedParts).toEqual([2]);
    fireEvent.mouseLeave(row);
    expect(viewportStore.get().highlightedParts).toEqual([]);
  });

  it("lets go of the part picked out when it goes away", () => {
    const { unmount } = render(<PartList version={version()} />);
    fireEvent.mouseEnter(screen.getByRole("checkbox", { name: "shell" }).closest("li")!);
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
    fireEvent.mouseEnter(screen.getByRole("checkbox", { name: "shell" }).closest("li")!);
    expect(viewportStore.get().highlightedParts).toEqual([]);
  });

  it("marks the row of the part picked in the viewport", () => {
    render(<PartList version={version()} />);
    act(() => viewportStore.selectPart(1));
    const rows = screen.getAllByRole("checkbox").map((c) => c.closest("label")!);
    expect(rows.map((row) => row.classList.contains("selected"))).toEqual([false, true, false]);
  });

  it("lists nothing for a model printed whole", () => {
    const whole = { ...version(), artifacts: [{ kind: "glb", bytes: 1, part: 0 }] } as Version;
    const { container } = render(<PartList version={whole} />);
    expect(container).toBeEmptyDOMElement();
  });
});

describe("PartList drawn from a file that groups its parts", () => {
  // chassis, and a body group holding shell and wheel_fl.
  const TREE = [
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
    viewportStore.setPartTree(TREE);
    render(<PartList version={version()} />);
    const body = screen.getByRole("checkbox", { name: "body" }).closest("li")!;
    expect(within(body).getAllByRole("checkbox").map((c) => c.closest("label")!.textContent)).toEqual([
      "body",
      "shell",
      "wheel_fl",
    ]);
  });

  it("hides every part of a group when its row is unticked, and shows them again", () => {
    viewportStore.setPartTree(TREE);
    render(<PartList version={version()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "body" }));
    expect(viewportStore.get().hiddenParts).toEqual([1, 2]);
    fireEvent.click(screen.getByRole("checkbox", { name: "body" }));
    expect(viewportStore.get().hiddenParts).toEqual([]);
  });

  it("shows a group with some of its parts hidden as neither ticked nor unticked", () => {
    viewportStore.setPartTree(TREE);
    render(<PartList version={version()} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "shell" }));
    const body = screen.getByRole("checkbox", { name: "body" }) as HTMLInputElement;
    expect(body.indeterminate).toBe(true);
    // As a browser ticks an indeterminate box: everything below it shown.
    fireEvent.click(body);
    expect(viewportStore.get().hiddenParts).toEqual([]);
  });

  it("picks out every part of a group pointed at", () => {
    viewportStore.setPartTree(TREE);
    render(<PartList version={version()} />);
    const row = screen.getByRole("checkbox", { name: "body" }).closest("label")!;
    fireEvent.mouseEnter(row);
    expect(viewportStore.get().highlightedParts).toEqual([1, 2]);
    fireEvent.mouseLeave(row);
    expect(viewportStore.get().highlightedParts).toEqual([]);
  });

  it("lists parts drawn from one solid as one row of them all", () => {
    viewportStore.setPartTree([
      { name: "chassis", parts: [0], children: [] },
      { name: "wheel", parts: [1, 2], children: [] },
    ]);
    render(<PartList version={version()} />);
    expect(screen.getByRole("checkbox", { name: "wheel × 2" })).toBeChecked();
    fireEvent.click(screen.getByRole("checkbox", { name: "wheel × 2" }));
    expect(viewportStore.get().hiddenParts).toEqual([1, 2]);
  });

  it("marks the row of the part picked in the viewport, inside its group", () => {
    viewportStore.setPartTree(TREE);
    render(<PartList version={version()} />);
    act(() => viewportStore.selectPart(2));
    expect(screen.getByRole("checkbox", { name: "wheel_fl" }).closest("label")).toHaveClass("selected");
    expect(screen.getByRole("checkbox", { name: "body" }).closest("label")).not.toHaveClass("selected");
  });

  it("keeps the flat list for a tree that does not list this version's parts", () => {
    viewportStore.setPartTree([{ name: "other", parts: [0, 9], children: [{ name: "x", parts: [0, 9], children: [] }] }]);
    render(<PartList version={version()} />);
    expect(screen.queryByRole("checkbox", { name: "other" })).toBeNull();
    expect(screen.getAllByRole("checkbox")).toHaveLength(3);
  });
});
