import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { Chips, type Facet } from "./ItemCard";

const CATEGORIES: Facet[] = [
  { key: "gear", label: "gear", count: 9 },
  { key: "bracket", label: "bracket", count: 7 },
  { key: "hinge", label: "hinge", count: 4 },
  { key: "knob", label: "knob", count: 2 },
];

describe("Chips", () => {
  it("shows a count as its own number beside the label", () => {
    render(<Chips facets={CATEGORIES} active={null} allLabel="All" onPick={() => {}} />);

    const chip = screen.getByRole("button", { name: "gear (9)" });
    expect(chip.querySelector(".chip-count")?.textContent).toBe("9");
  });

  it("names a counted chip with its count apart from the label", () => {
    // A browser joins an inline span to the text before it, so without a name of
    // its own "gear" and "9" would be read as "gear9".
    render(<Chips facets={CATEGORIES} active={null} allLabel="All" onPick={() => {}} />);

    expect(screen.getByText("gear").closest("button")).toHaveAttribute("aria-label", "gear (9)");
  });

  it("names an uncounted chip by its label alone", () => {
    render(
      <Chips facets={[{ key: "gear", label: "gear" }]} active={null} allLabel="All" onPick={() => {}} />,
    );

    expect(screen.getByRole("button", { name: "gear" })).not.toHaveAttribute("aria-label");
  });

  it("shows the first few and says how many more there are", () => {
    render(
      <Chips facets={CATEGORIES} active={null} allLabel="All" collapseAfter={2} onPick={() => {}} />,
    );

    expect(screen.getByRole("button", { name: "gear (9)" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "bracket (7)" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "hinge (4)" })).toBeNull();
    expect(screen.getByRole("button", { name: "+ 2 more" })).toBeInTheDocument();
  });

  it("shows the rest when asked", () => {
    render(
      <Chips facets={CATEGORIES} active={null} allLabel="All" collapseAfter={2} onPick={() => {}} />,
    );

    fireEvent.click(screen.getByRole("button", { name: "+ 2 more" }));

    expect(screen.getByRole("button", { name: "knob (2)" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /more/ })).toBeNull();
  });

  it("moves focus to the first chip it revealed", () => {
    // The button pressed is gone once pressed; left alone, focus would fall
    // back to the top of the document.
    render(
      <Chips facets={CATEGORIES} active={null} allLabel="All" collapseAfter={2} onPick={() => {}} />,
    );

    fireEvent.click(screen.getByRole("button", { name: "+ 2 more" }));

    expect(screen.getByRole("button", { name: "hinge (4)" })).toHaveFocus();
  });

  it("folds back to the first few when asked", () => {
    render(
      <Chips facets={CATEGORIES} active={null} allLabel="All" collapseAfter={2} onPick={() => {}} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "+ 2 more" }));

    fireEvent.click(screen.getByRole("button", { name: "Show fewer" }));

    expect(screen.queryByRole("button", { name: "hinge (4)" })).toBeNull();
    expect(screen.getByRole("button", { name: "+ 2 more" })).toHaveFocus();
  });

  it("keeps the chosen chip in view even when it is past the cut", () => {
    // Hiding the one filter that is narrowing the list would leave a person
    // looking at a short list with nothing on screen saying why.
    render(
      <Chips facets={CATEGORIES} active="knob" allLabel="All" collapseAfter={2} onPick={() => {}} />,
    );

    expect(screen.getByRole("button", { name: "knob (2)" })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: "+ 1 more" })).toBeInTheDocument();
  });

  it("offers no more when everything already fits", () => {
    render(
      <Chips facets={CATEGORIES} active={null} allLabel="All" collapseAfter={4} onPick={() => {}} />,
    );

    expect(screen.queryByRole("button", { name: /more/ })).toBeNull();
  });

  it("picks a chip's key and clears it when picked again", () => {
    const onPick = vi.fn();
    const { rerender } = render(
      <Chips facets={CATEGORIES} active={null} allLabel="All" onPick={onPick} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "hinge (4)" }));
    expect(onPick).toHaveBeenLastCalledWith("hinge");

    rerender(<Chips facets={CATEGORIES} active="hinge" allLabel="All" onPick={onPick} />);
    fireEvent.click(screen.getByRole("button", { name: "hinge (4)" }));
    expect(onPick).toHaveBeenLastCalledWith(null);
  });
});
