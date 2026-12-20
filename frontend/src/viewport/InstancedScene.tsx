/** A nested version drawn from its scene document: one geometry per distinct
 * item and level, an instance per placement.
 *
 * Every leaf is a box from the scene first, so the model has its size before a
 * mesh arrives; each item's coarsest level comes next, and once the camera has
 * been still the finer levels its size on screen asks for. What is drawn, and
 * what each arrival rebuilds, is the {@link InstancedModel}'s; this mounts its
 * buckets, tells the viewport each time they change, and picks by instance. A
 * click selects the outermost unit under the pointer, and a double click goes
 * one level in. */
import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useRef } from "react";
import * as THREE from "three";

import type { SceneDocument } from "../api";
import { CLICK_SLOP_PX } from "./partView";
import { clickSelect, doubleClickSelect, lodFor, pickedLeaf, TO_GLTF, type SceneLeaf } from "./scene";
import { useInstancedModel } from "./useInstancedModel";
import { viewportStore } from "./viewportStore";

/** How many frames the camera has to be still before levels are chosen again. */
const STILL_FRAMES = 20;
/** A scene this viewer can draw: the document, its leaves, and each leaf's part ordinal. */
export interface SceneView {
  doc: SceneDocument;
  leaves: SceneLeaf[];
  ordinals: number[];
}

/** How many pixels across a sphere of `radius` at `centre` is on screen. */
export function pixelsAcross(centre: THREE.Vector3, radius: number, camera: THREE.Camera, height: number): number {
  const up = new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion).multiplyScalar(radius);
  const a = centre.clone().project(camera);
  const b = centre.clone().add(up).project(camera);
  return Math.abs(b.y - a.y) * height;
}

/** Each item's largest size on screen, of the leaves not hidden. */
export function largestOnScreen(view: SceneView, hidden: readonly number[], camera: THREE.Camera, height: number): Map<string, number> {
  const largest = new Map<string, number>();
  view.leaves.forEach((leaf, i) => {
    const bbox = view.doc.items[leaf.item]?.bbox;
    if (!bbox || hidden.includes(view.ordinals[i])) return;
    const sphere = new THREE.Box3(new THREE.Vector3(...bbox[0]), new THREE.Vector3(...bbox[1])).getBoundingSphere(
      new THREE.Sphere(),
    );
    const centre = sphere.center.applyMatrix4(leaf.world).multiplyScalar(view.doc.scale).applyMatrix4(TO_GLTF);
    // A placement only moves and turns, so the radius scales as the frames do.
    const px = pixelsAcross(centre, sphere.radius * view.doc.scale * 0.001, camera, height);
    largest.set(leaf.item, Math.max(largest.get(leaf.item) ?? 0, px));
  });
  return largest;
}

/** The level each item asks for at its largest size on screen, of the levels
 * it is served at: what a still camera has the model load. */
export function levelsWanted(view: SceneView, hidden: readonly number[], camera: THREE.Camera, height: number): Map<string, string> {
  const wanted = new Map<string, string>();
  for (const [key, px] of largestOnScreen(view, hidden, camera, height)) {
    const lod = lodFor(px, Object.keys(view.doc.items[key]?.mesh ?? {}));
    if (lod) wanted.set(key, lod);
  }
  return wanted;
}

export function InstancedScene({ view, color }: { view: SceneView; color: () => THREE.Color }) {
  const camera = useThree((s) => s.camera);
  const height = useThree((s) => s.size.height);
  const { model } = useInstancedModel(view);
  const buckets = model.buckets();

  // Hidden, lit and selected as the store says, applied only when they change.
  useEffect(() => {
    let shown: unknown[] | null = null;
    const apply = () => {
      const s = viewportStore.get();
      const now = [s.hiddenParts, s.highlightedParts, s.selectedPart, s.selectedPath];
      if (shown && now.every((v, i) => v === shown![i])) return;
      shown = now;
      model.show(s, color());
    };
    apply();
    return viewportStore.subscribe(apply);
  }, [model, color]);

  // Once the camera has been still, each item at the level its largest
  // placement on screen asks for.
  const still = useRef({ frames: 0, matrix: new THREE.Matrix4(), done: false });
  useFrame(() => {
    const at = still.current;
    if (!at.matrix.equals(camera.matrixWorld)) {
      at.matrix.copy(camera.matrixWorld);
      at.frames = 0;
      at.done = false;
      return;
    }
    if (at.done || ++at.frames < STILL_FRAMES) return;
    at.done = true;
    for (const [key, lod] of levelsWanted(view, viewportStore.get().hiddenParts, camera, height)) model.want(key, lod);
  });

  const pick = (e: ThreeEvent<MouseEvent>, twice: boolean) => {
    if (viewportStore.get().tool !== "none" || e.delta > CLICK_SLOP_PX) return;
    const bucket = buckets.find((b) => b.mesh === e.object);
    if (!bucket) return;
    const leafIndex = pickedLeaf(bucket, e.instanceId);
    if (leafIndex === undefined) return;
    e.stopPropagation();
    const leaf = view.leaves[leafIndex];
    const current = viewportStore.get().selectedPath;
    const path = twice ? doubleClickSelect(view.doc, current, leaf.chain) : clickSelect(view.doc, current, leaf.chain);
    const atLeaf = path !== null && path[path.length - 1] === leaf.node;
    viewportStore.selectPath(path, atLeaf ? view.ordinals[leafIndex] : null);
  };

  return (
    <>
      {buckets.map((bucket) => (
        <primitive
          key={bucket.mesh.uuid}
          object={bucket.mesh}
          onClick={(e: ThreeEvent<MouseEvent>) => pick(e, false)}
          onDoubleClick={(e: ThreeEvent<MouseEvent>) => pick(e, true)}
        />
      ))}
    </>
  );
}
