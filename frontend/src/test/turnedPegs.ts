/** Round pegs sharing one geometry, each placed at a turn under a node of its
 * own, as the viewer draws a whole-assembly file holding once a solid the
 * engine placed several times, some of them at a turn. A box taken from the
 * shared geometry's box turned by each placement is wider than what the pegs
 * draw; `drawn` is the box of what they draw, as a baked copy of each placement
 * gives it. */
import * as THREE from "three";
import { expect } from "vitest";

import { encodeGlb, type GlbNode } from "./glb";

const AT: { x: number; turn: [number, number, number] }[] = [
  { x: 0, turn: [0.7, 0, 0.4] },
  { x: 3, turn: [0.9, 0, 0.4] },
  { x: 6, turn: [1.1, 0, 0.4] },
];

function peg(): THREE.BufferGeometry {
  return new THREE.CylinderGeometry(0.5, 0.5, 4, 48);
}

/** The box a baked copy of every mesh under `root` would draw. */
export function bakedBox(root: THREE.Object3D): THREE.Box3 {
  root.updateMatrixWorld(true);
  const box = new THREE.Box3();
  root.traverse((node) => {
    const mesh = node as THREE.Mesh;
    if (!mesh.isMesh) return;
    const copy = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
    copy.computeBoundingBox();
    box.union(copy.boundingBox!);
  });
  return box;
}

export function corners(box: THREE.Box3): number[] {
  return [...box.min.toArray(), ...box.max.toArray()];
}

/** `box` is `drawn`, to the float32 a baked copy's points are stored in. */
export function expectDrawn(box: THREE.Box3, drawn: THREE.Box3): void {
  corners(box).forEach((c, i) => expect(c).toBeCloseTo(corners(drawn)[i], 5));
}

/** `count` of the pegs, in a row: one alone is longest along a side its turn
 * widens, where a row is longest along the row. */
export function turnedPegs(count = AT.length): { model: THREE.Group; drawn: THREE.Box3 } {
  const geometry = peg();
  const model = new THREE.Group();
  for (const { x, turn } of AT.slice(0, count)) {
    const node = new THREE.Group();
    node.position.set(x, 0, 0);
    node.rotation.set(...turn);
    node.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial()));
    model.add(node);
  }
  return { model, drawn: bakedBox(model) };
}

/** The same pegs written as an engine file: one geometry, a turned node per peg. */
export function turnedPegsGlb(): ArrayBuffer {
  const geometry = peg();
  const nodes: GlbNode[] = AT.map(({ x, turn }, i) => {
    const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(...turn));
    return { name: `peg${i}`, translation: [x, 0, 0], rotation: [q.x, q.y, q.z, q.w], primitives: [geometry] };
  });
  return encodeGlb(nodes);
}
