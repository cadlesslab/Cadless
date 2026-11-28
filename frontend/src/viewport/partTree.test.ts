/** The parts tree, read from files parsed with three's own GLTFLoader. */
import * as THREE from "three";
import { describe, expect, it } from "vitest";

import { encodeGlb, type GlbNode, parseGlb } from "../test/glb";
import { partTree } from "./partTree";
import { partNodes } from "./wholeAssembly";

function cube(x = 0): THREE.BufferGeometry {
  const g = new THREE.BoxGeometry(1, 1, 1).toNonIndexed();
  g.setIndex(Array.from({ length: g.getAttribute("position").count }, (_, i) => i));
  return g.translate(x, 0, 0);
}

async function treeOf(roots: GlbNode[], ordinals?: number[]) {
  const gltf = await parseGlb(encodeGlb(roots));
  const nodes = partNodes(gltf);
  return partTree(gltf.scene, nodes, ordinals ?? nodes.map((_, i) => i));
}

describe("partTree", () => {
  it("nests the parts as the file groups them, under the whole-model root", async () => {
    const tree = await treeOf([
      { name: "chassis", primitives: [cube()] },
      {
        name: "body",
        children: [
          { name: "shell", primitives: [cube(1)] },
          { name: "seat", primitives: [cube(2)] },
        ],
      },
    ]);
    expect(tree).toEqual([
      { name: "chassis", parts: [0], children: [] },
      {
        name: "body",
        parts: [1, 2],
        children: [
          { name: "shell", parts: [1], children: [] },
          { name: "seat", parts: [2], children: [] },
        ],
      },
    ]);
  });

  it("names the parts by the ordinals they are drawn as", async () => {
    const tree = await treeOf(
      [{ name: "a", primitives: [cube()] }, { name: "g", children: [{ name: "b", primitives: [cube(1)] }] }],
      [4, 7],
    );
    expect(tree?.map((n) => n.parts)).toEqual([[4], [7]]);
  });

  it("keeps two sibling groups of one label apart", async () => {
    const tree = await treeOf([
      { name: "leg", children: [{ name: "foot", primitives: [cube()] }] },
      { name: "leg", children: [{ name: "foot", primitives: [cube(1)] }] },
    ]);
    expect(tree?.map((n) => [n.name, n.parts])).toEqual([
      ["leg", [0]],
      ["leg", [1]],
    ]);
  });

  it("lists parts of one name drawn from one solid as one row of them all", async () => {
    const bolt = [cube()];
    const tree = await treeOf([
      { name: "plate", primitives: [cube(3)] },
      { name: "bolt", translation: [1, 0, 0], primitives: bolt },
      { name: "bolt", translation: [2, 0, 0], primitives: bolt },
    ]);
    expect(tree).toEqual([
      { name: "plate", parts: [0], children: [] },
      { name: "bolt", parts: [1, 2], children: [] },
    ]);
  });

  it("keeps one solid under two names as two rows", async () => {
    const wheel = [cube()];
    const tree = await treeOf([
      { name: "wheel_fl", translation: [1, 0, 0], primitives: wheel },
      { name: "wheel_fr", translation: [2, 0, 0], primitives: wheel },
    ]);
    expect(tree).toBeNull();
  });

  it("keeps one solid in two colours as two rows", async () => {
    const bolt = [cube()];
    const tree = await treeOf([
      { name: "bolt", translation: [1, 0, 0], color: [1, 0, 0, 1], primitives: bolt },
      { name: "bolt", translation: [2, 0, 0], color: [0, 0, 1, 1], primitives: bolt },
    ]);
    expect(tree).toBeNull();
  });

  it("does not take a shared name for one solid", async () => {
    const tree = await treeOf([
      { name: "bolt", primitives: [cube()] },
      { name: "bolt", primitives: [cube(1)] },
    ]);
    expect(tree).toBeNull();
  });

  it("is null for a file that groups nothing", async () => {
    expect(
      await treeOf([
        { name: "a", primitives: [cube()] },
        { name: "b", primitives: [cube(1)] },
      ]),
    ).toBeNull();
  });
});
