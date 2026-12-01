import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import type { Version } from "../api";
import { UnverifiedBanner } from "./UnverifiedBanner";

const version = (unverified?: boolean) => ({ id: 7, unverified }) as Version;

describe("UnverifiedBanner", () => {
  it("marks a model drawn from files this engine did not rebuild", () => {
    render(<UnverifiedBanner version={version(true)} previewing={false} />);
    expect(screen.getByRole("status")).toHaveTextContent("Unverified preview");
  });

  it("says nothing over a version this engine built, or while something else is previewed", () => {
    for (const [v, previewing] of [
      [version(false), false],
      [version(undefined), false],
      [null, false],
      [version(true), true],
    ] as const) {
      const { container, unmount } = render(<UnverifiedBanner version={v} previewing={previewing} />);
      expect(container).toBeEmptyDOMElement();
      unmount();
    }
  });
});
