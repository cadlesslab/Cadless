import { screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { Project, Version } from "../api";
import { renderWithProviders } from "../test/utils";
import { Viewport } from "./Viewport";

// The scene needs WebGL, which the test DOM has none of: the canvas draws
// nothing here, and what is checked is the page laid over it.
vi.mock("@react-three/fiber", () => ({ Canvas: () => null, useFrame: vi.fn(), useThree: vi.fn() }));
vi.mock("@react-three/drei", () => {
  const nothing = () => null;
  return {
    Bounds: nothing, GizmoHelper: nothing, GizmoViewcube: nothing, Grid: nothing, Html: nothing,
    useGLTF: Object.assign(vi.fn(), { clear: vi.fn() }),
  };
});

const project: Project = {
  id: 1, name: "Old kit", created_at: "", updated_at: "", current_version_id: 7, is_catalog: true,
};

function version(unverified: boolean): Version {
  return {
    id: 7, project_id: 1, prompt: "p", code: "", ok: true, error: null, volume: null, bbox: null,
    created_at: "", parameters: {}, parent_version_id: null, plan_step: null,
    artifacts: [{ kind: "glb", bytes: 1, part: 0 }], unverified,
  };
}

const seeded = (unverified: boolean) => ({
  activeProjectId: 1, projects: [project], versions: [version(unverified)], activeVersionId: 7,
});

describe("Viewport", () => {
  it("marks a model drawn from an unverified preview where it is looked at", () => {
    renderWithProviders(<Viewport />, seeded(true));
    expect(screen.getByTestId("unverified-banner")).toBeInTheDocument();
  });

  it("marks nothing over a model the engine built", () => {
    renderWithProviders(<Viewport />, seeded(false));
    expect(screen.queryByTestId("unverified-banner")).toBeNull();
  });
});
