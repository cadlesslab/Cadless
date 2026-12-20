import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { SceneDocument, SceneNode } from "../api";
import { InstancedModel, type LoadMesh } from "./instancedModel";
import { leafParts, sceneLeaves, type ItemMesh } from "./scene";

const at = (x: number): number[] => new THREE.Matrix4().makeTranslation(x, 0, 0).toArray();
const BOX: [[number, number, number], [number, number, number]] = [
  [0, 0, 0],
  [1, 1, 1],
];

/** Four wheels and a body, and a bolt served at no level. */
function scene() {
  const nodes: SceneNode[] = [{ item: "root", name: "kit", children: [1, 2, 3, 4, 5, 6] }];
  for (let i = 0; i < 4; i++) nodes.push({ item: "wheel", name: `wheel[${i}]`, m: at(i * 10) });
  nodes.push({ item: "body", name: "body", m: at(0) });
  nodes.push({ item: "bolt", name: "bolt", m: at(50) });
  const doc: SceneDocument = {
    scene: 1,
    unit: "mm",
    scale: 1,
    up: "z",
    root: 0,
    items: {
      wheel: { name: "wheel", kind: "leaf", bbox: BOX, mesh: { lod0: { bytes: 9 }, lod2: { bytes: 1 } } },
      body: { name: "body", kind: "leaf", bbox: BOX, mesh: { lod2: { bytes: 1 } } },
      bolt: { name: "bolt", kind: "leaf", bbox: BOX, mesh: {} },
    },
    nodes,
  };
  const leaves = sceneLeaves(doc)!;
  const parts = leaves.map((leaf, index) => ({ index, name: doc.nodes[leaf.node].name, path: [], color: null }));
  return { doc, leaves, ordinals: leafParts(doc, leaves, parts)! };
}

function mesh(): ItemMesh {
  return { geometry: new THREE.BoxGeometry(1, 1, 1), materials: [new THREE.MeshStandardMaterial()] };
}

/** A loader whose answers the test gives, one by one, by `key|lod`. */
function loader() {
  const pending = new Map<string, { resolve: (m: ItemMesh | null) => void; reject: (e: unknown) => void }>();
  const load = vi.fn<LoadMesh>(
    (key, lod) => new Promise((resolve, reject) => pending.set(`${key}|${lod}`, { resolve, reject })),
  );
  const answer = async (tag: string, given: ItemMesh | null | Error) => {
    const waiting = pending.get(tag)!;
    pending.delete(tag);
    if (given instanceof Error) waiting.reject(given);
    else waiting.resolve(given);
    await Promise.resolve();
    await Promise.resolve();
  };
  return { load, answer };
}

const VIEW = { hiddenParts: [], highlightedParts: [], selectedPart: null, selectedPath: null };

afterEach(() => vi.restoreAllMocks());

describe("InstancedModel", () => {
  it("rebuilds only the arriving item's bucket and the boxes, and keeps what is hidden hidden", async () => {
    const { load, answer } = loader();
    const changed = vi.fn();
    const model = new InstancedModel(scene(), mesh(), load, changed);
    model.show({ ...VIEW, hiddenParts: [1] }, new THREE.Color());
    model.want("body", "lod2");
    await answer("body|lod2", mesh());
    const body = model.buckets().find((b) => b.key === "body")!;

    model.want("wheel", "lod2");
    await answer("wheel|lod2", mesh());

    expect(model.buckets().find((b) => b.key === "body")).toBe(body);
    const wheels = model.buckets().find((b) => b.key === "wheel")!;
    expect(wheels.mesh.count).toBe(3);
    expect(model.buckets().find((b) => b.key === "")!.leaves).toEqual([5]);
    expect(changed).toHaveBeenCalledTimes(2);
  });

  it("is ready once every item served at some level has its first mesh", async () => {
    const { load, answer } = loader();
    const model = new InstancedModel(scene(), mesh(), load, vi.fn());
    model.want("wheel", "lod2");
    model.want("body", "lod2");
    await answer("wheel|lod2", mesh());
    expect(model.ready()).toBe(false);

    await answer("body|lod2", mesh());

    expect(model.ready()).toBe(true);
  });

  it("leaves an item it could not load as it is drawn, says so once, and asks no more", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const { load, answer } = loader();
    const model = new InstancedModel(scene(), mesh(), load, vi.fn());
    model.want("body", "lod2");

    await answer("body|lod2", new Error("404"));
    model.want("body", "lod2");

    expect(load).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(model.level("body")).toBeNull();
    expect(model.buckets().find((b) => b.key === "")!.leaves).toContain(4);
    expect(model.ready()).toBe(false); // the wheels have not come
  });

  it("goes back to a level it drew before without loading it again", async () => {
    const { load, answer } = loader();
    const model = new InstancedModel(scene(), mesh(), load, vi.fn(), 1);
    const coarse = mesh();
    const body = mesh();
    const dropped = vi.spyOn(body.geometry, "dispose");
    model.want("wheel", "lod2");
    await answer("wheel|lod2", coarse);
    model.want("body", "lod2");
    await answer("body|lod2", body);
    model.want("wheel", "lod0");
    await answer("wheel|lod0", mesh());

    model.want("wheel", "lod2");

    expect(load).toHaveBeenCalledTimes(3);
    expect(model.level("wheel")).toBe("lod2");
    expect(model.buckets().find((b) => b.key === "wheel")!.mesh.geometry).toBe(coarse.geometry);
    expect(dropped).not.toHaveBeenCalled(); // drawn, so never kept nor freed
  });

  it("frees a kept level once more are kept than its bound", async () => {
    const { load, answer } = loader();
    const model = new InstancedModel(scene(), mesh(), load, vi.fn(), 0);
    const first = mesh();
    const freed = vi.spyOn(first.geometry, "dispose");
    model.want("wheel", "lod2");
    await answer("wheel|lod2", first);

    model.want("wheel", "lod0");
    await answer("wheel|lod0", mesh());

    expect(freed).toHaveBeenCalled();
  });

  it("draws an item at the level it is asked for next, and leaves the boxes as they were", async () => {
    const { load, answer } = loader();
    const model = new InstancedModel(scene(), mesh(), load, vi.fn());
    model.want("wheel", "lod2");
    await answer("wheel|lod2", mesh());
    const boxes = model.buckets().find((b) => b.key === "")!;
    const fine = mesh();

    model.want("wheel", "lod0");
    await answer("wheel|lod0", fine);

    expect(model.level("wheel")).toBe("lod0");
    expect(model.buckets().find((b) => b.key === "wheel")!.mesh.geometry).toBe(fine.geometry);
    // No item came or went from the boxes: they are the same mesh, not rebuilt.
    expect(model.buckets().find((b) => b.key === "")).toBe(boxes);
  });
});
