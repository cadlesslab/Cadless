import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ItemRow } from "./ItemRow";

function row(props: Partial<Parameters<typeof ItemRow>[0]> = {}) {
  return (
    <ItemRow
      title="L-Bracket"
      meta="bracket · CC-BY-4.0"
      fallbackIcon={<i data-testid="fallback" />}
      onOpen={() => {}}
      {...props}
    />
  );
}

describe("ItemRow", () => {
  it("opens on its title, which is what makes the row reachable by name", () => {
    const onOpen = vi.fn();
    render(row({ onOpen }));

    fireEvent.click(screen.getByRole("button", { name: "L-Bracket" }));

    expect(onOpen).toHaveBeenCalledOnce();
  });

  it("shows its meta line beside the title", () => {
    render(row());

    expect(screen.getByText("bracket · CC-BY-4.0")).toBeInTheDocument();
  });

  it("reads its meta line out as the row's description", () => {
    // The title is the button's whole name, so without this a screen reader
    // never hears the line that says where an item came from.
    render(row());

    expect(screen.getByRole("button", { name: "L-Bracket" })).toHaveAccessibleDescription(
      "bracket · CC-BY-4.0",
    );
  });

  it("keeps its marks out of the part of the line that is cut short", () => {
    // A mark is what a row says that is worth noticing — that an item is
    // unverified, that it is here already. At the end of one line that runs
    // out, it is the first thing an ellipsis takes.
    render(row({ marks: " · Unverified" }));

    expect(screen.getByText("· Unverified").closest(".item-row-facts")).toBeNull();
    expect(screen.getByText("bracket · CC-BY-4.0").closest(".item-row-facts")).not.toBeNull();
  });

  it("reads its marks out with the meta line", () => {
    render(row({ marks: " · Unverified" }));

    expect(screen.getByRole("button", { name: "L-Bracket" })).toHaveAccessibleDescription(
      "bracket · CC-BY-4.0 · Unverified",
    );
  });

  it("runs an action without opening the row", () => {
    // An action nested inside the open button would be a button in a button:
    // a click on Customize would open the item as well, and a screen reader
    // would announce one control where there are two.
    const onOpen = vi.fn();
    const onCustomize = vi.fn();
    render(row({ onOpen, actions: <button onClick={onCustomize}>Customize</button> }));

    fireEvent.click(screen.getByRole("button", { name: "Customize" }));

    expect(onCustomize).toHaveBeenCalledOnce();
    expect(onOpen).not.toHaveBeenCalled();
  });

  it("falls back to the icon when a picture fails to arrive", () => {
    render(row({ thumbnailUrl: "/a.png" }));

    fireEvent.error(document.querySelector(".item-row img") as HTMLImageElement);

    expect(document.querySelector(".item-row img")).toBeNull();
    expect(screen.getByTestId("fallback")).toBeInTheDocument();
  });

  it("marks the row that is open as the current one", () => {
    render(row({ selected: true }));

    expect(screen.getByRole("button", { name: "L-Bracket" })).toHaveAttribute(
      "aria-current",
      "true",
    );
  });

  it("refuses to open while held", () => {
    const onOpen = vi.fn();
    render(row({ onOpen, disabled: true }));

    fireEvent.click(screen.getByRole("button", { name: "L-Bracket" }));

    expect(onOpen).not.toHaveBeenCalled();
  });
});
