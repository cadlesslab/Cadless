/** Geometry welding for loaded GLBs (#14).
 *
 * The OCCT exporter tessellates every B-Rep face as its own glTF primitive, so
 * a house model arrives as hundreds of sibling meshes whose seam vertices are
 * duplicated rather than shared. Unshared seams open sub-pixel cracks that
 * shimmer as dark lines while the camera orbits. Merging sibling primitives
 * (per material) and welding duplicate vertices closes coplanar seams;
 * crease-edge vertices keep distinct normals and are left split, so shading is
 * unchanged. */
import * as THREE from "three";
import {
  mergeGeometries,
  mergeVertices,
} from "three/examples/jsm/utils/BufferGeometryUtils.js";

const WELDED = "__welded";

/** Welded geometry by what it was welded from, for the parts of one file.
 *
 * The loader hands every primitive that reads the same accessors the same
 * geometry, so a file that keeps a solid placed more than once as one set of
 * accessors, with one mesh per place over them, loads as one geometry at every
 * place. Keyed by the loaded geometries, so such a solid is merged and welded
 * once and drawn from one geometry at all of its places; keying by the file's
 * mesh would share nothing, there being one mesh a place. */
export type WeldCache = Map<string, THREE.BufferGeometry>;

function isPlainMesh(o: THREE.Object3D): o is THREE.Mesh {
  return (o as THREE.Mesh).isMesh && !(o as THREE.SkinnedMesh).isSkinnedMesh;
}

/** Attribute signature — mergeGeometries requires identical attribute sets. */
function signature(g: THREE.BufferGeometry): string {
  return Object.keys(g.attributes).sort().join(",") + (g.index ? "|i" : "");
}

/** What a run of sibling meshes merges into: their geometries where each sits.
 * The material is left out, since it is the mesh's and not the geometry's: one
 * solid in two colours is still one geometry. */
function mergeKey(meshes: THREE.Mesh[]): string {
  return meshes.map((m) => `${m.geometry.uuid}@${m.matrix.elements.join(",")}`).join(";");
}

/** Merge each same-material, same-signature run of sibling meshes into one. */
function mergeSiblings(parent: THREE.Object3D, cache: WeldCache | undefined, tolerance: number): void {
  const groups = new Map<string, THREE.Mesh[]>();
  for (const child of parent.children) {
    if (!isPlainMesh(child) || Array.isArray(child.material)) continue;
    const key = `${child.material.uuid}|${signature(child.geometry)}`;
    const list = groups.get(key) ?? [];
    list.push(child);
    groups.set(key, list);
  }
  for (const meshes of groups.values()) {
    if (meshes.length < 2) continue;
    meshes.forEach((m) => m.updateMatrix());
    const key = `merged|${mergeKey(meshes)}`;
    let merged = cache?.get(key) ?? null;
    if (!merged) {
      const parts = meshes.map((m) => {
        // bake each mesh's local transform so the merged mesh can sit at the
        // parent's frame untransformed
        const g = m.geometry.clone();
        if (!m.matrix.equals(new THREE.Matrix4())) g.applyMatrix4(m.matrix);
        return g;
      });
      merged = mergeGeometries(parts, false);
      parts.forEach((g) => g.dispose());
      if (!merged) continue; // incompatible attributes — leave these siblings be
      if (cache) {
        // Welded here rather than by the pass after, so the cache holds what is
        // drawn and not the unwelded merge beside it for as long as the file.
        const welded = mergeVertices(merged, tolerance);
        if (welded !== merged) merged.dispose();
        merged = welded;
        cache.set(key, merged);
        cache.set(`welded|${merged.uuid}`, merged);
      }
    }
    const first = meshes[0];
    const replacement = new THREE.Mesh(merged, first.material);
    replacement.name = first.name;
    for (const m of meshes) {
      parent.remove(m);
      m.geometry.dispose();
    }
    parent.add(replacement);
  }
}

/**
 * Weld a loaded model in place: merge sibling primitives per material, then
 * deduplicate vertices whose full attribute sets coincide. Idempotent — safe
 * to call on drei's cached scenes.
 *
 * With a `cache`, geometry welded once is handed to every later mesh welded
 * from the same loaded geometry, so the models welded through one cache share
 * it. Nothing in the cache is disposed here: a geometry another model draws
 * from is not this one's to free.
 */
export function weldModel(root: THREE.Object3D, tolerance = 1e-4, cache?: WeldCache): void {
  if (root.userData[WELDED]) return;
  root.userData[WELDED] = true;

  const parents = new Set<THREE.Object3D>();
  root.traverse((o) => {
    if (isPlainMesh(o) && o.parent) parents.add(o.parent);
  });
  parents.forEach((parent) => mergeSiblings(parent, cache, tolerance));

  root.traverse((o) => {
    if (!isPlainMesh(o)) return;
    const key = `welded|${o.geometry.uuid}`;
    let welded = cache?.get(key);
    if (!welded) {
      welded = mergeVertices(o.geometry, tolerance);
      cache?.set(key, welded);
    }
    if (welded !== o.geometry) {
      if (!cache) o.geometry.dispose();
      o.geometry = welded;
    }
  });
}
