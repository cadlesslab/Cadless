import { act, render } from "@testing-library/react";
import { createRef, type RefObject } from "react";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";

import { Appearance } from "./effects";
import { SectionPlane, TriangleCounter } from "./inspectionScene";
import { viewportStore } from "./viewportStore";

// The section reads the renderer, which the test DOM has none of: one renderer,
// the same on every render, as a canvas has.
vi.mock("@react-three/fiber", () => {
  const state = { gl: {} };
  return { useThree: (pick: (s: unknown) => unknown) => pick(state) };
});

function model(): { ref: RefObject<THREE.Group>; group: THREE.Group } {
  const group = new THREE.Group();
  group.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial()));
  const ref = createRef<THREE.Group>() as { current: THREE.Group | null };
  ref.current = group;
  return { ref: ref as RefObject<THREE.Group>, group };
}

/** A mesh that arrives after the model was mounted, as an instanced scene's do. */
function arrive(group: THREE.Group): THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial> {
  const late = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
  group.add(late);
  return late;
}

afterEach(() => {
  act(() => {
    viewportStore.setDisplayMode("shaded");
    viewportStore.setTool("none");
    viewportStore.modelChanged(false);
  });
});

describe("what applies itself to the model", () => {
  it("draws a mesh arriving after the model was mounted as the display mode says", () => {
    const { ref, group } = model();
    act(() => viewportStore.setDisplayMode("xray"));
    render(<Appearance modelRef={ref} />);
    const late = arrive(group);

    act(() => viewportStore.modelChanged(false));

    expect(late.material.transparent).toBe(true);
    expect(late.material.depthWrite).toBe(false);
  });

  it("cuts a mesh arriving after the model was mounted by the section", () => {
    const { ref, group } = model();
    act(() => viewportStore.setTool("section"));
    render(<SectionPlane modelRef={ref} />);
    const late = arrive(group);

    act(() => viewportStore.modelChanged(false));

    expect(late.material.clippingPlanes).toHaveLength(1);
  });

  it("counts the triangles again as meshes arrive, and none while they stand in for the model", () => {
    const { ref, group } = model();
    act(() => viewportStore.modelChanged(true));
    render(<TriangleCounter modelRef={ref} />);
    expect(viewportStore.get().triangleCount).toBeNull();
    arrive(group);

    act(() => viewportStore.modelChanged(false));

    expect(viewportStore.get().triangleCount).toBe(24);
  });
});
