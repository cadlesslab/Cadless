import { act, renderHook } from "@testing-library/react";
import { StrictMode, type ReactNode } from "react";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { SceneDocument, SceneNode } from "../api";
import { leafParts, sceneLeaves, type ItemMesh } from "./scene";
import { useInstancedModel } from "./useInstancedModel";
import { viewportStore } from "./viewportStore";

const at = (x: number): number[] => new THREE.Matrix4().makeTranslation(x, 0, 0).toArray();

/** Two pins, served at one level. */
function view() {
  const nodes: SceneNode[] = [
    { item: "root", name: "kit", children: [1, 2] },
    { item: "pin", name: "pin", m: at(0) },
    { item: "pin", name: "pin", m: at(5) },
  ];
  const doc: SceneDocument = {
    scene: 1,
    unit: "mm",
    scale: 1,
    up: "z",
    root: 0,
    items: { pin: { name: "pin", kind: "leaf", bbox: [[0, 0, 0], [1, 1, 1]], mesh: { lod2: { bytes: 1 } } } },
    nodes,
  };
  const leaves = sceneLeaves(doc)!;
  const parts = leaves.map((_, index) => ({ index, name: "pin", path: [], color: null }));
  return { doc, leaves, ordinals: leafParts(doc, leaves, parts)! };
}

/** A loader that never answers: only the boxes are drawn. */
const waiting = () => new Promise<ItemMesh | null>(() => {});

afterEach(() => act(() => viewportStore.modelChanged(false)));

describe("useInstancedModel", () => {
  it("draws the boxes with the first render, before any effect has run", () => {
    const seen: number[] = [];
    const scene = view();

    renderHook(() => {
      const { model } = useInstancedModel(scene, waiting);
      seen.push(model.buckets().reduce((n, b) => n + b.mesh.count, 0));
    });

    // What frames and measures the model reads it as it mounts: it has a size then.
    expect(seen[0]).toBe(2);
  });

  it("tells the viewport a model is drawn and its meshes are on their way", () => {
    const before = viewportStore.get().modelRevision;
    const scene = view();

    renderHook(() => useInstancedModel(scene, waiting));

    expect(viewportStore.get().modelRevision).toBeGreaterThan(before);
    expect(viewportStore.get().modelPending).toBe(true);
  });

  it("draws again once a mount run twice has freed its first model", () => {
    const load = vi.fn(waiting);
    const wrapper = ({ children }: { children: ReactNode }) => <StrictMode>{children}</StrictMode>;
    const scene = view();

    const { result } = renderHook(() => useInstancedModel(scene, load), { wrapper });

    expect(result.current.model.disposed).toBe(false);
    expect(load).toHaveBeenCalled();
  });
});
