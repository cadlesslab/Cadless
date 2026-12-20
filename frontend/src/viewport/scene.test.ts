import * as THREE from "three";
import { mergeGeometries, mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { describe, expect, it } from "vitest";

import type { PartRef, SceneDocument, SceneNode } from "../api";
import {
  boxBucket,
  clickSelect,
  doubleClickSelect,
  itemBucket,
  itemMesh,
  leafParts,
  litLeaves,
  lodFor,
  meshMatrix,
  pickedLeaf,
  sceneLeaves,
  sceneTree,
  showLeaves,
  type Bucket,
  type ItemMesh,
} from "./scene";

const at = (x: number, y = 0, z = 0): number[] => new THREE.Matrix4().makeTranslation(x, y, z).toArray();
const mirrorX = (x: number): number[] => new THREE.Matrix4().makeScale(-1, 1, 1).setPosition(x, 0, 0).toArray();
const turnZ = (x: number): number[] => new THREE.Matrix4().makeRotationZ(Math.PI / 2).setPosition(x, 0, 0).toArray();
const BOX: [[number, number, number], [number, number, number]] = [
  [0, 0, 0],
  [10, 10, 10],
];

function doc(nodes: SceneNode[], scale = 1): SceneDocument {
  return {
    scene: 1,
    unit: "mm",
    scale,
    up: "z",
    root: 0,
    items: {
      car: { name: "car", kind: "assembly", bbox: null, mesh: {} },
      axle: { name: "axle", kind: "assembly", bbox: null, mesh: {} },
      wheel: { name: "wheel", kind: "leaf", bbox: BOX, mesh: { lod0: { bytes: 9 }, lod2: { bytes: 1 } } },
      body: { name: "body", kind: "leaf", bbox: BOX, mesh: { lod1: { bytes: 5 } } },
    },
    nodes,
  };
}

/** A car of a body and two axles of two wheels each: nested two deep. */
function car(): SceneDocument {
  return doc([
    { item: "root", name: "kit", children: [1] },
    { item: "car", name: "car", m: at(0), use: "unit", children: [2, 3, 6] },
    { item: "body", name: "body", m: at(0, 0, 5) },
    { item: "axle", name: "axle", m: at(0, 0, 0), use: "unit", children: [4, 5] },
    { item: "wheel", name: "wheel[0]", m: at(-10) },
    { item: "wheel", name: "wheel[1]", m: at(10) },
    { item: "axle", name: "rear", m: at(0, 40, 0), use: "opened", children: [7, 8] },
    { item: "wheel", name: "wheel[0]", m: at(-10) },
    { item: "wheel", name: "wheel[1]", m: turnZ(10) },
  ]);
}

function part(index: number, name: string, path: string[]): PartRef {
  return { index, name, path, color: null };
}

const CAR_PARTS = [
  part(0, "body", ["car"]),
  part(1, "wheel[0]", ["car", "axle"]),
  part(2, "wheel[1]", ["car", "axle"]),
  part(3, "wheel[0]", ["car", "rear"]),
  part(4, "wheel[1]", ["car", "rear"]),
];

function mesh(color = 0xffffff): ItemMesh {
  return { geometry: new THREE.BoxGeometry(1, 1, 1), materials: [new THREE.MeshStandardMaterial({ color })] };
}

describe("sceneLeaves", () => {
  it("places each leaf by every matrix above it, depth first", () => {
    const leaves = sceneLeaves(car())!;

    expect(leaves.map((l) => l.node)).toEqual([2, 4, 5, 7, 8]);
    expect(leaves[3].chain).toEqual([1, 6, 7]);
    expect(new THREE.Vector3().setFromMatrixPosition(leaves[3].world).toArray()).toEqual([-10, 40, 0]);
  });

  it("reads no document of another version, none reaching a node twice, and none that mirrors", () => {
    expect(sceneLeaves({ ...car(), scene: 2 })).toBeNull();
    const looped = car();
    looped.nodes[3].children = [4, 4];
    expect(sceneLeaves(looped)).toBeNull();
    const mirrored = car();
    mirrored.nodes[8].m = mirrorX(10);
    expect(sceneLeaves(mirrored)).toBeNull();
  });

  it("reads no document whose children are not a list", () => {
    const broken = car();
    (broken.nodes[3] as { children: unknown }).children = null;
    expect(sceneLeaves(broken)).toBeNull();
  });
});

describe("meshMatrix", () => {
  it("draws a mesh in glTF's frame: Z up turned to Y up, a thousand millimetres a metre", () => {
    const placed = meshMatrix(new THREE.Matrix4().makeTranslation(0, 0, 5), 2);

    // The mesh's own origin, and a point a metre up glTF's Y (the build's Z).
    expect(new THREE.Vector3(0, 0, 0).applyMatrix4(placed).toArray().map((v) => +v.toFixed(9))).toEqual([0, 0.01, 0]);
    expect(new THREE.Vector3(0, 1, 0).applyMatrix4(placed).toArray().map((v) => +v.toFixed(9))).toEqual([0, 2.01, 0]);
  });
});

describe("buckets", () => {
  it("draws a solid placed many times from one geometry, an instance a placement", () => {
    const nodes: SceneNode[] = [{ item: "root", name: "kit", children: [] }];
    for (let i = 0; i < 12; i++) {
      nodes[0].children!.push(nodes.length);
      nodes.push({ item: "wheel", name: `wheel[${i}]`, m: at(i * 20) });
    }
    const scene = doc(nodes);
    const wheel = mesh();

    const bucket = itemBucket(scene, sceneLeaves(scene)!, "wheel", wheel)!;

    expect(bucket.mesh.count).toBe(12);
    expect(bucket.mesh.geometry).toBe(wheel.geometry);
  });

  it("stands one box geometry in for every leaf whose item has no mesh yet", () => {
    const scene = car();
    const box = mesh();

    const bucket = boxBucket(scene, sceneLeaves(scene)!, new Set(["body"]), box)!;

    expect(bucket.mesh.geometry).toBe(box.geometry);
    expect(bucket.leaves).toEqual([1, 2, 3, 4]);
  });
});

describe("showLeaves", () => {
  it("leaves a hidden leaf out of the count and colours a lit one", () => {
    const scene = car();
    const bucket = itemBucket(scene, sceneLeaves(scene)!, "wheel", mesh())!;
    const accent = new THREE.Color(1, 0, 0);

    showLeaves(bucket, new Set([1]), new Set([3]), accent);

    expect(bucket.mesh.count).toBe(3);
    expect(bucket.slots).toEqual([2, 3, 4]);
    const colour = new THREE.Color();
    bucket.mesh.getColorAt(1, colour);
    expect(colour.equals(accent)).toBe(true);
    bucket.mesh.getColorAt(0, colour);
    expect(colour.equals(new THREE.Color(1, 1, 1))).toBe(true);
  });

  it("lights every leaf under the node selected", () => {
    const scene = car();
    const leaves = sceneLeaves(scene)!;

    const lit = litLeaves(leaves, [0, 1, 2, 3, 4], { selectedPath: [1, 3], selectedPart: null, highlightedParts: [] });

    expect([...lit]).toEqual([1, 2]);
  });
});

describe("picking by path", () => {
  const scene = car();
  const leaves = sceneLeaves(scene)!;
  const frontWheel = leaves[2].chain; // car / axle / wheel[1]

  it("selects the outermost unit with a click, and goes in one level a double click", () => {
    const unit = clickSelect(scene, null, frontWheel);
    expect(unit).toEqual([1]);
    expect(clickSelect(scene, unit, frontWheel)).toEqual([1]);
    // A click inside what is selected keeps it, however deep it is.
    expect(clickSelect(scene, [1, 3], frontWheel)).toEqual([1, 3]);

    const axle = doubleClickSelect(scene, unit, frontWheel);
    expect(axle).toEqual([1, 3]);
    expect(doubleClickSelect(scene, axle, frontWheel)).toEqual([1, 3, 5]);
  });

  it("passes through a member its parent opens", () => {
    // The rear axle is opened, so a double click in the car reaches its wheel.
    expect(doubleClickSelect(scene, [1], leaves[3].chain)).toEqual([1, 6, 7]);
  });

  it("starts again at the outermost unit for a leaf outside the selection", () => {
    expect(clickSelect(scene, [1, 3], leaves[0].chain)).toEqual([1]);
  });
});

describe("leafParts", () => {
  it("finds each leaf's part by its groups and name, in part order", () => {
    const scene = car();
    const shuffled = [CAR_PARTS[3], CAR_PARTS[0], CAR_PARTS[4], CAR_PARTS[1], CAR_PARTS[2]];

    expect(leafParts(scene, sceneLeaves(scene)!, shuffled)).toEqual([0, 1, 2, 3, 4]);
  });

  it("maps nothing where the scene does not place the version's parts", () => {
    const scene = car();
    const renamed = CAR_PARTS.map((p) => (p.index === 2 ? { ...p, name: "tyre" } : p));

    expect(leafParts(scene, sceneLeaves(scene)!, renamed)).toBeNull();
    expect(leafParts(scene, sceneLeaves(scene)!, CAR_PARTS.slice(1))).toBeNull();
    const extra = { ...CAR_PARTS[0], index: CAR_PARTS.length };
    expect(leafParts(scene, sceneLeaves(scene)!, [...CAR_PARTS, extra])).toBeNull();
  });
});

describe("sceneTree", () => {
  it("lists the groups, and a solid's sibling copies as one row of them", () => {
    const scene = car();
    const leaves = sceneLeaves(scene)!;

    const [carRow] = sceneTree(scene, leaves, [0, 1, 2, 3, 4]);

    expect(carRow.name).toBe("car");
    expect(carRow.children.map((row) => [row.name, row.parts])).toEqual([
      ["body", [0]],
      ["axle", [1, 2]],
      ["rear", [3, 4]],
    ]);
    expect(carRow.children[1].children).toEqual([{ name: "wheel", parts: [1, 2], children: [] }]);
  });
});

describe("lodFor", () => {
  it("takes the level a size asks for, else the nearest coarser, else the nearest finer", () => {
    expect(lodFor(1000, ["lod0", "lod1", "lod2"])).toBe("lod0");
    expect(lodFor(100, ["lod0", "lod1", "lod2"])).toBe("lod1");
    expect(lodFor(10, ["lod0", "lod1", "lod2"])).toBe("lod2");
    expect(lodFor(1000, ["lod1", "lod2"])).toBe("lod1");
    expect(lodFor(10, ["lod0"])).toBe("lod0");
    expect(lodFor(10, [])).toBeNull();
  });
});

describe("itemMesh", () => {
  it("merges a file's meshes into one geometry, a group per material, each where the file puts it", () => {
    const red = new THREE.MeshStandardMaterial({ color: 0xff0000 });
    const blue = new THREE.MeshStandardMaterial({ color: 0x0000ff });
    const root = new THREE.Group();
    const a = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), red);
    const b = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), red);
    b.position.set(5, 0, 0);
    const c = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), blue);
    root.add(a, b, c);

    const found = itemMesh(root, mergeGeometries, (g) => mergeVertices(g, 1e-4))!;

    expect(found.materials).toEqual([red, blue]);
    // Two boxes in red and one in blue, as many corners each as a box has.
    expect(found.geometry.groups.map((g) => [g.materialIndex, g.count])).toEqual([
      [0, 72],
      [1, 36],
    ]);
    found.geometry.computeBoundingBox();
    expect(found.geometry.boundingBox!.max.x).toBeCloseTo(5.5);
  });
});

describe("pickedLeaf", () => {
  it("reads the leaf an instance draws through the slots, which hiding moves down", () => {
    const bucket = { slots: [0, 2, 3] } as unknown as Bucket;

    expect(pickedLeaf(bucket, 1)).toBe(2);
    expect(pickedLeaf(bucket, undefined)).toBeUndefined();
  });
});
