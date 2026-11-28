/** The parts of a whole-assembly file as the file groups them.
 *
 * Read from the file's own nodes rather than from the paths a version lists:
 * two sibling groups the build gave one label have one path and are still two
 * groups, which only the nodes tell apart, and a catalog kit lists no paths at
 * all. Kept apart from the Canvas so it can be tested on a parsed file. */
import type * as THREE from "three";

export interface PartTreeNode {
  /** The node's own name in the file: a group's, or a part's. */
  name: string;
  /** Every part below this row, by ordinal, in part order. */
  parts: number[];
  /** What is inside a group; empty for a row of parts. */
  children: PartTreeNode[];
}

interface Building extends PartTreeNode {
  children: Building[];
  /** What the part is drawn from; null for a group, or a part drawn from nothing. */
  identity: string | null;
}

function nameOf(object: THREE.Object3D): string {
  return ((object.userData.name as string | undefined) ?? object.name).trim();
}

/** The geometry a part node draws, what it is drawn in, and where each piece
 * sits inside it.
 *
 * Two parts drawn from the same loaded geometry are the same solid: the loader
 * hands every primitive that reads the same accessors one geometry. Nothing
 * short of that is taken as sameness — a shared name is not — and the same
 * solid in two colours is two rows, since one row shows one swatch. */
function identityOf(node: THREE.Object3D): string | null {
  const pieces: string[] = [];
  node.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const drawn = (Array.isArray(mesh.material) ? mesh.material : [mesh.material]).map((m) => m?.uuid);
    const piece = `${mesh.geometry.uuid}:${drawn.join("+")}`;
    pieces.push(o === node ? piece : `${piece}@${o.matrix.elements.join(",")}`);
  });
  return pieces.length ? pieces.sort().join(";") : null;
}

/** Sibling parts of one name drawn from one solid, as one row of them all. */
function folded(nodes: Building[]): Building[] {
  const out: Building[] = [];
  const seen = new Map<string, Building>();
  for (const node of nodes) {
    if (node.children.length) {
      node.children = folded(node.children);
      out.push(node);
      continue;
    }
    const key = node.identity === null ? null : `${node.name}\u0000${node.identity}`;
    const same = key === null ? undefined : seen.get(key);
    if (same) {
      same.parts.push(...node.parts);
      continue;
    }
    if (key !== null) seen.set(key, node);
    out.push(node);
  }
  return out;
}

/** A tree as the part list is handed it: with the file it was read from, so a
 * list showing another version's parts never shows it while that file is still
 * the one mounted. */
export interface PublishedPartTree {
  url: string;
  nodes: PartTreeNode[];
}

function bare(node: Building): PartTreeNode {
  return { name: node.name, parts: node.parts, children: node.children.map(bare) };
}

/** The file's parts as a tree, `nodes[i]` being part `ordinals[i]`, or null when
 * the file groups nothing and no two parts are one solid — a flat list says it
 * all then.
 *
 * Groups that wrap the whole model, the writer's Z-up root among them, are
 * unwrapped: a row that holds every part says nothing a list does not. */
export function partTree(
  scene: THREE.Object3D,
  nodes: readonly THREE.Object3D[],
  ordinals: readonly number[],
): PartTreeNode[] | null {
  const groups = new Map<THREE.Object3D, Building>();
  let top: Building[] = [];
  nodes.forEach((node, i) => {
    const chain: THREE.Object3D[] = [];
    for (let o = node.parent; o && o !== scene; o = o.parent) chain.unshift(o);
    let siblings = top;
    for (const object of chain) {
      let group = groups.get(object);
      if (!group) {
        group = { name: nameOf(object), parts: [], children: [], identity: null };
        groups.set(object, group);
        siblings.push(group);
      }
      group.parts.push(ordinals[i]);
      siblings = group.children;
    }
    siblings.push({ name: nameOf(node), parts: [ordinals[i]], children: [], identity: identityOf(node) });
  });
  while (top.length === 1 && top[0].children.length) top = top[0].children;
  top = folded(top);
  if (top.every((node) => !node.children.length && node.parts.length === 1)) return null;
  return top.map(bare);
}
