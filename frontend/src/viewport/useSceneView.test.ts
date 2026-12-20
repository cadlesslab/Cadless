import { renderHook, waitFor } from "@testing-library/react";
import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { SceneDocument, Version } from "../api";
import { useSceneView, viewerDrawing } from "./useSceneView";

const at = (x: number): number[] => new THREE.Matrix4().makeTranslation(x, 0, 0).toArray();

const SCENE: SceneDocument = {
  scene: 1,
  unit: "mm",
  scale: 1,
  up: "z",
  root: 0,
  items: { k: { name: "pin", kind: "leaf", bbox: [[0, 0, 0], [1, 1, 1]], mesh: { lod2: { bytes: 1 } } } },
  nodes: [
    { item: "r", name: "kit", children: [1, 2] },
    { item: "k", name: "pin", m: at(0) },
    { item: "k", name: "pin", m: at(5) },
  ],
};

/** A version of two pins, with a motion where told. */
function version(id: number, motion = false): Version {
  const artifacts = [0, 1].map((part) => ({ kind: "glb", bytes: 1, part }));
  if (motion) artifacts.push({ kind: "assembly", bytes: 1, part: 0 });
  const parts = [0, 1].map((index) => ({ index, name: "pin", path: [], color: null }));
  return { id, ok: true, artifacts, parts } as unknown as Version;
}

function serve(status: number, body: unknown) {
  const fetchFn = vi.fn().mockResolvedValue({
    ok: status >= 200 && status < 300,
    status,
    statusText: "x",
    json: async () => body,
    headers: new Headers(),
  });
  vi.stubGlobal("fetch", fetchFn);
  return fetchFn;
}

afterEach(() => vi.unstubAllGlobals());

describe("useSceneView", () => {
  it("draws a version from its scene where the scene places its parts", async () => {
    serve(200, SCENE);
    const { result } = renderHook(() => useSceneView(version(3), false));
    expect(result.current).toEqual({ view: null, pending: true });
    await waitFor(() => expect(result.current.pending).toBe(false));
    expect(result.current.view?.ordinals).toEqual([0, 1]);
  });

  it("draws a version with no stored tree as it always was", async () => {
    serve(404, { detail: "no stored tree for this version" });
    const { result } = renderHook(() => useSceneView(version(3), false));
    await waitFor(() => expect(result.current.pending).toBe(false));
    expect(result.current.view).toBeNull();
  });

  it("draws a version whose scene cannot be read as it always was", async () => {
    serve(200, { ...SCENE, nodes: [{ item: "r", name: "kit", children: null }] });
    const { result } = renderHook(() => useSceneView(version(3), false));
    await waitFor(() => expect(result.current.pending).toBe(false));
    expect(result.current.view).toBeNull();
  });

  it("asks nothing of a version with a motion to play, and draws it as it always was", () => {
    const fetchFn = serve(200, SCENE);
    const { result } = renderHook(() => useSceneView(version(3, true), false));
    expect(result.current).toEqual({ view: null, pending: false });
    expect(fetchFn).not.toHaveBeenCalled();
  });
});

describe("viewerDrawing", () => {
  const view = {} as unknown as NonNullable<Parameters<typeof viewerDrawing>[1]["view"]>;

  it("draws nothing while the scene is asked for, then the scene or the files", () => {
    expect(viewerDrawing(true, { view: null, pending: true })).toBe("loading");
    expect(viewerDrawing(true, { view, pending: false })).toBe("scene");
    expect(viewerDrawing(true, { view: null, pending: false })).toBe("files");
    expect(viewerDrawing(false, { view: null, pending: true })).toBe("nothing");
  });
});
