/** Each part drawn as the store says: shown or hidden, and lit while it is
 * picked out from the part list or selected in the viewport.
 *
 * Applied to the group each part is drawn in, so it works the same whether the
 * parts came from one whole-assembly file or a file each. Picking a part out
 * lights its own materials and later puts them back exactly as they were,
 * rather than swapping in other materials: the display mode and the opacity are
 * set on whatever materials are there, and a swapped-in copy would carry them
 * off with it. Kept apart from the Canvas so it can be tested on plain objects. */
import * as THREE from "three";

import { viewportStore } from "./viewportStore";

const HIGHLIGHT_INTENSITY = 0.45;

/** What a material looked like before it was lit, so it can be put back. */
const unlit = new WeakMap<THREE.Material, { emissive: THREE.Color; intensity: number }>();

function light(root: THREE.Object3D, color: THREE.Color | null): void {
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    for (const m of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
      // Only a material that can glow: one without an emissive colour is left
      // as it is rather than replaced.
      const mat = m as THREE.MeshStandardMaterial;
      if (!mat.emissive) continue;
      const before = unlit.get(mat);
      if (color) {
        if (!before) unlit.set(mat, { emissive: mat.emissive.clone(), intensity: mat.emissiveIntensity });
        mat.emissive.copy(color);
        mat.emissiveIntensity = HIGHLIGHT_INTENSITY;
      } else if (before) {
        mat.emissive.copy(before.emissive);
        mat.emissiveIntensity = before.intensity;
        unlit.delete(mat);
      }
    }
  });
}

/** What the parts are drawn as: which are hidden, which are picked out, and
 * which one is selected. */
export interface PartViewState {
  hiddenParts: readonly number[];
  highlightedParts: readonly number[];
  selectedPart: number | null;
  /** The parts a chapter being played shows, every other one hidden; absent or null for all. */
  chapterParts?: readonly number[] | null;
}

/** Show or hide part `part`, and light it while it is picked out or selected. */
export function showPart(group: THREE.Object3D, part: number, view: PartViewState, color: THREE.Color): void {
  group.visible =
    !view.hiddenParts.includes(part) && (view.chapterParts == null || view.chapterParts.includes(part));
  const lit = view.selectedPart === part || view.highlightedParts.includes(part);
  light(group, lit ? color : null);
}

/** Put a part back as it was loaded: shown, and not picked out. */
export function restorePart(group: THREE.Object3D): void {
  group.visible = true;
  light(group, null);
}

/** Keep every part in `groups` as the store says, from now until the returned
 * function is called.
 *
 * Applied only when what is hidden, picked out or selected changes: the store also
 * changes on every frame an assembly plays, and walking every mesh of the
 * model on each of those would be work that changes nothing. */
export function followPartView(
  groups: Map<number, THREE.Object3D>,
  color: () => THREE.Color,
): () => void {
  let shown: PartViewState | null = null;
  const apply = () => {
    const state = viewportStore.get();
    if (
      shown &&
      state.hiddenParts === shown.hiddenParts &&
      state.highlightedParts === shown.highlightedParts &&
      state.selectedPart === shown.selectedPart &&
      state.chapterParts === shown.chapterParts
    ) {
      return;
    }
    shown = {
      hiddenParts: state.hiddenParts,
      highlightedParts: state.highlightedParts,
      selectedPart: state.selectedPart,
      chapterParts: state.chapterParts,
    };
    groups.forEach((group, part) => showPart(group, part, state, color()));
  };
  apply();
  return viewportStore.subscribe(apply);
}

/** The first hit that lands on something drawn.
 *
 * A ray goes through a hidden part as though it were there — three.js tests
 * what a ray crosses, not what is drawn — so a point measured on the first hit
 * could sit on a part nobody can see. */
export function firstDrawnHit<T extends { object: THREE.Object3D }>(
  hits: readonly T[],
): T | undefined {
  return hits.find((hit) => {
    for (let o: THREE.Object3D | null = hit.object; o; o = o.parent) if (!o.visible) return false;
    return true;
  });
}

/** The first hit on `target` that lands on something drawn.
 *
 * A handler is handed the hits of every object that listens, not only its own —
 * the view cube's among them, drawn over the model in a space of its own — so a
 * point measured on the model is taken from the model's hits alone. */
export function firstDrawnHitOn<T extends { object: THREE.Object3D; eventObject: THREE.Object3D }>(
  hits: readonly T[],
  target: THREE.Object3D,
): T | undefined {
  return firstDrawnHit(hits.filter((hit) => hit.eventObject === target));
}

/** The ordinal of the part whose group holds `object`, or null for none. */
export function partUnder(object: THREE.Object3D, groups: ReadonlyMap<number, THREE.Object3D>): number | null {
  const partOf = new Map<THREE.Object3D, number>();
  groups.forEach((group, part) => partOf.set(group, part));
  for (let o: THREE.Object3D | null = object; o; o = o.parent) {
    const part = partOf.get(o);
    if (part !== undefined) return part;
  }
  return null;
}

/** How far, in pixels, a release may lie from its press for it to still be a
 * click. Past it the press was an orbit or a pan, and ending one is not
 * choosing a part. Two, matching react-three-fiber, which calls the canvas's
 * miss handler only for a release within two pixels of its press, so a click
 * picks and lets go alike; nothing ties the two, so change both or neither. */
export const CLICK_SLOP_PX = 2;

/** What a click in the canvas does to the selection: the part it lands on, null
 * where it lands on nothing drawn, or undefined where it is no pick at all —
 * the end of a drag, or a click a tool such as measuring has taken. */
export function pickedPart<T extends { object: THREE.Object3D; eventObject: THREE.Object3D }>(
  hits: readonly T[],
  target: THREE.Object3D,
  groups: ReadonlyMap<number, THREE.Object3D>,
  pointer: { delta: number; tool: string },
): number | null | undefined {
  if (pointer.tool !== "none" || pointer.delta > CLICK_SLOP_PX) return undefined;
  const hit = firstDrawnHitOn(hits, target);
  return hit ? partUnder(hit.object, groups) : null;
}

/** Whether the viewport shows the model as it is: no part hidden, none picked
 * out or selected. A picture taken otherwise — a thumbnail kept for the version
 * — would be a picture of something else. */
export function showsModelAsItIs(state: PartViewState): boolean {
  return state.hiddenParts.length === 0 && state.highlightedParts.length === 0 && state.selectedPart === null;
}

/** Whether a picture taken now is of the model: shown as it is, and drawn from
 * its own meshes rather than the boxes standing in while they arrive. */
export function picturesTheModel(state: PartViewState & { modelPending: boolean }): boolean {
  return showsModelAsItIs(state) && !state.modelPending;
}
