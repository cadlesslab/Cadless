import { describe, expect, it } from "vitest";

import type { Version } from "../api";
import { renderWithProviders } from "../test/utils";
import { Inspector } from "./Inspector";

function house(): Version {
  return {
    id: 7, project_id: 1, prompt: "", code: "", ok: true, error: null,
    volume: 158.058e9, bbox: [12400, 8400, 6900], created_at: "", parameters: {},
    parent_version_id: null, plan_step: null, artifacts: [],
  };
}

describe("Inspector", () => {
  it("says a version changed part by part has a script that does not hold the change", () => {
    const kept = { ...house(), code: "result = 1\n", from_tree: true };
    const { container } = renderWithProviders(<Inspector />, { versions: [kept], activeVersionId: 7 });
    expect(container.querySelector(".codepanel-kept")?.textContent).toMatch(
      /does not hold the latest change/,
    );
  });

  it("says nothing of the kind of a version whose script is its own", () => {
    const own = { ...house(), code: "result = 1\n" };
    const { container } = renderWithProviders(<Inspector />, { versions: [own], activeVersionId: 7 });
    expect(container.querySelector(".codepanel")).not.toBeNull();
    expect(container.querySelector(".codepanel-kept")).toBeNull();
  });

  it("writes a house's recorded size and volume in metres", () => {
    const { container } = renderWithProviders(<Inspector />, {
      versions: [house()],
      activeVersionId: 7,
    });
    const metrics = [...container.querySelectorAll(".detail-row .metric")].map((m) => m.textContent);
    expect(metrics).toEqual(["158.1 m³", "12.4 × 8.4 × 6.9 m"]);
  });
});
