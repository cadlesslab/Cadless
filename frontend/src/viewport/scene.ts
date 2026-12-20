/** A version's scene document as the instanced viewer draws it.
 *
 * The scene places each distinct item once in a tree of placements; the viewer
 * draws one geometry per item and level, placed by an instance per leaf. What
 * is decided here is pure, so it is tested without a canvas: which leaves the
 * tree places and where, which part of the version each one is, what a click
 * selects, which level a leaf is drawn at, and the instanced meshes themselves.
 *
 * **Frames.** A scene's matrices are in the build's frame (Z up, its own units)
 * and its meshes in glTF's (Y up, a metre a thousand units): a mesh is carried
 * back into the build's frame, placed, scaled by the scene's `scale` to
 * millimetres, and carried into glTF's again, which is the frame every other
 * model this viewer draws is in. */
import * as THREE from "three";

import type { PartRef, SceneDocument } from "../api";
import type { PartTreeNode } from "./partTree";

/** The scene document version this reads. */
export const SCENE_VERSION = 1;

/** The build's frame to glTF's: Z up to Y up, and a thousand units to a metre. */
export const TO_GLTF = new THREE.Matrix4().set(
  0.001, 0, 0, 0,
  0, 0, 0.001, 0,
  0, -0.001, 0, 0,
  0, 0, 0, 1,
);
const FROM_GLTF = TO_GLTF.clone().invert();

/** One placed leaf: its node, the item it draws, the nodes from the root's
 * first member down to it, and where the tree places it in the build's frame. */
export interface SceneLeaf {
  node: number;
  item: string;
  chain: number[];
  world: THREE.Matrix4;
}

/** Every leaf the tree places, depth first in the order the nodes list their
 * children, or null for a document this does not read: another version, a
 * node out of range, children that are not a list, a matrix that is not
 * sixteen finite numbers or that mirrors, or a node reached twice.
 *
 * A mirror is refused rather than drawn: a scene's placements are poses, a
 * turn and a move, so one that mirrors is no scene this reads, and drawing it
 * would turn its triangles inside out. */
export function sceneLeaves(doc: SceneDocument): SceneLeaf[] | null {
  if (doc.scene !== SCENE_VERSION || !Array.isArray(doc.nodes)) return null;
  const leaves: SceneLeaf[] = [];
  const seen = new Set<number>();
  const ahead: { index: number; chain: number[]; parent: THREE.Matrix4 }[] = [
    { index: doc.root, chain: [], parent: new THREE.Matrix4() },
  ];
  while (ahead.length) {
    const { index, chain, parent } = ahead.pop()!;
    const node = doc.nodes[index];
    if (node === undefined || seen.has(index)) return null;
    seen.add(index);
    let world = parent;
    if (index !== doc.root) {
      const m = node.m;
      if (!Array.isArray(m) || m.length !== 16 || !m.every(Number.isFinite)) return null;
      world = parent.clone().multiply(new THREE.Matrix4().fromArray(m));
      if (world.determinant() < 0) return null;
    }
    if (node.children === undefined) {
      leaves.push({ node: index, item: node.item, chain, world });
      continue;
    }
    if (!Array.isArray(node.children)) return null;
    for (let i = node.children.length - 1; i >= 0; i--) {
      const child = node.children[i];
      ahead.push({ index: child, chain: [...chain, child], parent: world });
    }
  }
  return leaves;
}

/** Where a mesh of a leaf placed at `world` is drawn: from glTF's frame into the
 * build's, placed, scaled to millimetres, and back into glTF's. */
export function meshMatrix(world: THREE.Matrix4, scale: number): THREE.Matrix4 {
  return TO_GLTF.clone()
    .multiply(new THREE.Matrix4().makeScale(scale, scale, scale))
    .multiply(world)
    .multiply(FROM_GLTF);
}

/** Where a unit cube standing in for a leaf of box `bbox` is drawn. */
export function boxMatrix(
  world: THREE.Matrix4,
  scale: number,
  bbox: [[number, number, number], [number, number, number]],
): THREE.Matrix4 {
  const [lo, hi] = bbox;
  const size = hi.map((h, i) => Math.max(h - lo[i], 1e-9));
  const centre = hi.map((h, i) => (h + lo[i]) / 2);
  return TO_GLTF.clone()
    .multiply(new THREE.Matrix4().makeScale(scale, scale, scale))
    .multiply(world)
    .multiply(new THREE.Matrix4().makeTranslation(centre[0], centre[1], centre[2]))
    .multiply(new THREE.Matrix4().makeScale(size[0], size[1], size[2]));
}

/** The names on a leaf's way down: each group it sits in, then its own. */
function labels(doc: SceneDocument, leaf: SceneLeaf): string[] {
  return leaf.chain.map((index) => doc.nodes[index].name);
}

/** The version's part ordinal each leaf is, or null where the scene's leaves
 * are not the version's parts.
 *
 * A leaf is the part whose groups and name are the leaf's own way down, the
 * first such part not already taken, in part order. Two parts alike in both
 * are told apart by order alone, which is enough for what reads the ordinal: a
 * part's name, colour and row, which the two share. */
export function leafParts(doc: SceneDocument, leaves: SceneLeaf[], parts: readonly PartRef[]): number[] | null {
  if (leaves.length !== parts.length || leaves.length === 0) return null;
  const taken = new Set<number>();
  const ordinals: number[] = [];
  for (const leaf of leaves) {
    const wanted = JSON.stringify(labels(doc, leaf));
    const part = parts.find((p) => !taken.has(p.index) && JSON.stringify([...p.path, p.name]) === wanted);
    if (part === undefined) return null;
    taken.add(part.index);
    ordinals.push(part.index);
  }
  return ordinals;
}

/** A leaf's name without the copy number a pattern gives it: `wheel[2]` is a `wheel`. */
function baseName(name: string): string {
  return name.replace(/\[\d+\]$/, "");
}

/** The parts as the scene groups them, for the part list: a row per group, and
 * sibling leaves of one item and one name folded into one row of them all. */
export function sceneTree(doc: SceneDocument, leaves: SceneLeaf[], ordinals: number[]): PartTreeNode[] {
  const ordinalOf = new Map(leaves.map((leaf, i) => [leaf.node, ordinals[i]]));
  const rows = (index: number): PartTreeNode[] => {
    const out: PartTreeNode[] = [];
    const folded = new Map<string, PartTreeNode>();
    for (const child of doc.nodes[index].children ?? []) {
      const node = doc.nodes[child];
      if (node.children !== undefined) {
        const children = rows(child);
        out.push({ name: node.name, parts: children.flatMap((row) => row.parts), children });
        continue;
      }
      const part = ordinalOf.get(child);
      if (part === undefined) continue;
      const fold = `${node.item}\u0000${baseName(node.name)}`;
      const same = folded.get(fold);
      if (same) {
        same.parts.push(part);
        same.name = baseName(node.name);
        continue;
      }
      const row = { name: node.name, parts: [part], children: [] };
      folded.set(fold, row);
      out.push(row);
    }
    return out;
  };
  const root = doc.nodes[doc.root];
  if (root.children === undefined) return [{ name: root.name, parts: [ordinals[0]], children: [] }];
  return rows(doc.root);
}

function isPrefix(prefix: readonly number[], chain: readonly number[]): boolean {
  return prefix.length <= chain.length && prefix.every((node, i) => chain[i] === node);
}

/** The depth, from `from` on, of the first node of `chain` that stands as a whole:
 * a member its parent opens is passed through to what it places. */
function unitAt(doc: SceneDocument, chain: readonly number[], from: number): number {
  for (let depth = from; depth < chain.length; depth++) {
    if (doc.nodes[chain[depth]].use !== "opened") return depth;
  }
  return chain.length - 1;
}

/** What a click on the leaf at `chain` selects: what is selected, where the leaf
 * is inside it, else the outermost unit the leaf is in. */
export function clickSelect(doc: SceneDocument, current: readonly number[] | null, chain: readonly number[]): number[] | null {
  if (chain.length === 0) return null;
  if (current && current.length > 0 && isPrefix(current, chain)) return [...current];
  return chain.slice(0, unitAt(doc, chain, 0) + 1);
}

/** What a double click on the leaf at `chain` selects: one level further in
 * where the leaf is inside what is selected, else what a click selects. */
export function doubleClickSelect(
  doc: SceneDocument,
  current: readonly number[] | null,
  chain: readonly number[],
): number[] | null {
  if (current && current.length > 0 && current.length < chain.length && isPrefix(current, chain)) {
    return chain.slice(0, unitAt(doc, chain, current.length) + 1);
  }
  return clickSelect(doc, current, chain);
}

/** The levels a mesh is served at, finest first. */
export const LODS = ["lod0", "lod1", "lod2"] as const;
/** The least projected size, in pixels, each level is drawn from; below the
 * last finer one, the coarsest. */
export const LOD_PIXELS: Record<string, number> = { lod0: 240, lod1: 48 };

/** The level a leaf `pixels` across on screen is drawn at, of those `available`:
 * the one its size asks for, else the nearest coarser, else the nearest finer;
 * null where none is. */
export function lodFor(pixels: number, available: readonly string[]): string | null {
  const wanted = pixels >= LOD_PIXELS.lod0 ? 0 : pixels >= LOD_PIXELS.lod1 ? 1 : 2;
  for (let at = wanted; at < LODS.length; at++) if (available.includes(LODS[at])) return LODS[at];
  for (let at = wanted - 1; at >= 0; at--) if (available.includes(LODS[at])) return LODS[at];
  return null;
}

/** One item's mesh as drawn: one geometry, its pieces in `materials` by group. */
export interface ItemMesh {
  geometry: THREE.BufferGeometry;
  materials: THREE.Material[];
}

/** An instanced mesh of one item, or of boxes standing in for items, and the
 * leaf each of its placements draws. `slots[i]` is the leaf instance `i` draws
 * now: hidden leaves are left out, so the count is the leaves shown. */
export interface Bucket {
  key: string;
  mesh: THREE.InstancedMesh;
  leaves: number[];
  matrices: THREE.Matrix4[];
  slots: number[];
}

function bucket(key: string, drawn: ItemMesh, leaves: number[], matrices: THREE.Matrix4[]): Bucket {
  const materials = drawn.materials;
  const mesh = new THREE.InstancedMesh(drawn.geometry, materials.length === 1 ? materials[0] : materials, leaves.length);
  mesh.name = key || "boxes";
  const made: Bucket = { key, mesh, leaves, matrices, slots: [] };
  showLeaves(made, new Set(), new Set(), new THREE.Color());
  return made;
}

/** The leaves of item `key`, by their place in `leaves`, drawn from its `mesh`. */
export function itemBucket(doc: SceneDocument, leaves: SceneLeaf[], key: string, mesh: ItemMesh): Bucket | null {
  const owned = leaves.flatMap((leaf, i) => (leaf.item === key ? [i] : []));
  if (owned.length === 0) return null;
  return bucket(key, mesh, owned, owned.map((i) => meshMatrix(leaves[i].world, doc.scale)));
}

/** A box standing in for each leaf whose item is not in `meshed`, scaled to the
 * item's box; a leaf whose item has no box is not drawn. Every box is one geometry. */
export function boxBucket(
  doc: SceneDocument,
  leaves: SceneLeaf[],
  meshed: ReadonlySet<string>,
  box: ItemMesh,
): Bucket | null {
  const owned = leaves.flatMap((leaf, i) => (!meshed.has(leaf.item) && doc.items[leaf.item]?.bbox ? [i] : []));
  if (owned.length === 0) return null;
  return bucket("", box, owned, owned.map((i) => boxMatrix(leaves[i].world, doc.scale, doc.items[leaves[i].item]!.bbox!)));
}

/** The leaf instance `instance` of `bucket` draws now, or undefined for none:
 * read through the slots, since hiding a leaf moves the ones after it down. */
export function pickedLeaf(bucket: Bucket, instance: number | undefined): number | undefined {
  return instance === undefined ? undefined : bucket.slots[instance];
}

const WHITE = new THREE.Color(1, 1, 1);

/** Draw `bucket` with the leaves of `hidden` left out and those of `lit` in `color`. */
export function showLeaves(bucket: Bucket, hidden: ReadonlySet<number>, lit: ReadonlySet<number>, color: THREE.Color): void {
  const slots = bucket.leaves.map((leaf, i) => ({ leaf, i })).filter(({ leaf }) => !hidden.has(leaf));
  slots.forEach(({ leaf, i }, slot) => {
    bucket.mesh.setMatrixAt(slot, bucket.matrices[i]);
    bucket.mesh.setColorAt(slot, lit.has(leaf) ? color : WHITE);
  });
  bucket.slots = slots.map(({ leaf }) => leaf);
  bucket.mesh.count = slots.length;
  bucket.mesh.instanceMatrix.needsUpdate = true;
  if (bucket.mesh.instanceColor) bucket.mesh.instanceColor.needsUpdate = true;
  // Read by the raycaster and by whatever frames the model: both are of the
  // placements drawn now.
  bucket.mesh.boundingBox = null;
  bucket.mesh.boundingSphere = null;
}

/** The leaves lit: those under what is selected, and those of the parts picked
 * out or selected in the part list. */
export function litLeaves(
  leaves: SceneLeaf[],
  ordinals: number[],
  view: { selectedPath: readonly number[] | null; selectedPart: number | null; highlightedParts: readonly number[] },
): Set<number> {
  const lit = new Set<number>();
  leaves.forEach((leaf, i) => {
    const part = ordinals[i];
    if (
      (view.selectedPath && view.selectedPath.length > 0 && isPrefix(view.selectedPath, leaf.chain)) ||
      view.selectedPart === part ||
      view.highlightedParts.includes(part)
    ) {
      lit.add(i);
    }
  });
  return lit;
}

/** An item's loaded glTF scene as one geometry: its meshes where the file puts
 * them, one group per material, each welded. Only positions and normals are
 * kept, so meshes of any attributes merge. Null where it holds no triangles. */
export function itemMesh(
  scene: THREE.Object3D,
  merge: (geometries: THREE.BufferGeometry[], groups: boolean) => THREE.BufferGeometry | null,
  weld: (geometry: THREE.BufferGeometry) => THREE.BufferGeometry,
): ItemMesh | null {
  scene.updateMatrixWorld(true);
  const byMaterial = new Map<THREE.Material, THREE.BufferGeometry[]>();
  scene.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh || Array.isArray(mesh.material)) return;
    const source = mesh.geometry;
    const position = source.getAttribute("position");
    if (!position) return;
    let geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", position.clone());
    const normal = source.getAttribute("normal");
    if (normal) geometry.setAttribute("normal", normal.clone());
    if (source.index) geometry.setIndex(source.index.clone());
    geometry = geometry.index ? geometry.toNonIndexed() : geometry;
    if (!normal) geometry.computeVertexNormals();
    geometry.applyMatrix4(mesh.matrixWorld);
    const list = byMaterial.get(mesh.material) ?? [];
    list.push(geometry);
    byMaterial.set(mesh.material, list);
  });
  const materials: THREE.Material[] = [];
  const pieces: THREE.BufferGeometry[] = [];
  for (const [material, geometries] of byMaterial) {
    const merged = merge(geometries, false);
    geometries.forEach((g) => g.dispose());
    if (!merged) continue;
    pieces.push(weld(merged));
    materials.push(material);
  }
  if (pieces.length === 0) return null;
  const geometry = pieces.length === 1 ? pieces[0] : merge(pieces, true);
  if (!geometry) return null;
  if (pieces.length > 1) pieces.forEach((g) => g.dispose());
  return { geometry, materials };
}
