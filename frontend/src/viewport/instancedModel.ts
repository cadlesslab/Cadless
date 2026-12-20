/** What an instanced scene draws, and how it changes as meshes arrive.
 *
 * Kept apart from the Canvas so it is tested without one: which buckets there
 * are, which are rebuilt when an item's mesh arrives (that item's and the
 * boxes', no other), which levels are kept for a return to them, what a failed
 * load leaves drawn, and when the first real meshes are in. */
import * as THREE from "three";

import {
  boxBucket,
  itemBucket,
  litLeaves,
  showLeaves,
  type Bucket,
  type ItemMesh,
  type SceneLeaf,
} from "./scene";
import type { SceneView } from "./InstancedScene";

/** What the parts are drawn as, as the viewport store holds it. */
export interface DrawnView {
  hiddenParts: readonly number[];
  highlightedParts: readonly number[];
  selectedPart: number | null;
  selectedPath: readonly number[] | null;
}

/** How many levels no item draws now are kept, for an item to go back to. */
export const KEPT_LEVELS = 64;

export type LoadMesh = (key: string, lod: string) => Promise<ItemMesh | null>;

function disposeMesh(mesh: ItemMesh): void {
  mesh.geometry.dispose();
  mesh.materials.forEach((m) => m.dispose());
}

export class InstancedModel {
  /** The bucket of each item drawn from its mesh, by key. */
  private items = new Map<string, Bucket>();
  private boxes: Bucket | null = null;
  /** The level each item is drawn at, and its mesh. */
  private drawn = new Map<string, { lod: string; mesh: ItemMesh }>();
  /** Levels no item draws now, oldest first, by `key|lod`. */
  private kept = new Map<string, ItemMesh>();
  private loading = new Set<string>();
  /** Items a load failed for: asked for again by nobody, drawn as they are. */
  private failed = new Set<string>();
  /** Items whose first level is still on its way. */
  private first: Set<string>;
  private shown: DrawnView | null = null;
  private color = new THREE.Color();
  private isDisposed = false;

  constructor(
    private readonly scene: SceneView,
    private readonly box: ItemMesh,
    private readonly load: LoadMesh,
    private readonly changed: () => void,
    private readonly keep = KEPT_LEVELS,
  ) {
    // An item served at no level never gets a mesh, and is waited for by nothing.
    this.first = new Set(
      scene.leaves.map((leaf) => leaf.item).filter((key) => Object.keys(scene.doc.items[key]?.mesh ?? {}).length > 0),
    );
    this.boxes = boxBucket(scene.doc, scene.leaves, new Set(), box);
  }

  /** The scene this draws. */
  get view(): SceneView {
    return this.scene;
  }

  /** Whether {@link dispose} has freed it: it draws nothing more. */
  get disposed(): boolean {
    return this.isDisposed;
  }

  get leaves(): SceneLeaf[] {
    return this.scene.leaves;
  }

  /** Every bucket drawn now. */
  buckets(): Bucket[] {
    return [...this.items.values(), ...(this.boxes ? [this.boxes] : [])];
  }

  /** The level `key` is drawn at, or null where it is still a box. */
  level(key: string): string | null {
    return this.drawn.get(key)?.lod ?? null;
  }

  /** Whether every item has its first mesh, or will get none: what is drawn is the
   * model and not the boxes standing in for it. */
  ready(): boolean {
    return this.first.size === 0;
  }

  /** Draw `key` at `lod`: from a level kept, or once it is loaded. An item a load
   * failed for is left as it is drawn. */
  want(key: string, lod: string): void {
    const tag = `${key}|${lod}`;
    if (this.isDisposed || this.failed.has(key) || this.level(key) === lod || this.loading.has(tag)) return;
    const kept = this.kept.get(tag);
    if (kept) {
      this.kept.delete(tag);
      this.draw(key, lod, kept);
      return;
    }
    this.loading.add(tag);
    this.load(key, lod).then(
      (mesh) => {
        this.loading.delete(tag);
        if (this.isDisposed) {
          if (mesh) disposeMesh(mesh);
          return;
        }
        if (mesh) this.draw(key, lod, mesh);
        else this.fail(key, lod, "it holds no triangles");
      },
      (reason: unknown) => {
        this.loading.delete(tag);
        if (!this.isDisposed) this.fail(key, lod, reason);
      },
    );
  }

  /** Apply what is hidden, picked out and selected to every bucket. */
  show(view: DrawnView, color: THREE.Color): void {
    this.shown = view;
    this.color = color;
    const hidden = new Set(
      this.scene.leaves.flatMap((_, i) => (view.hiddenParts.includes(this.scene.ordinals[i]) ? [i] : [])),
    );
    const lit = litLeaves(this.scene.leaves, this.scene.ordinals, view);
    for (const bucket of this.buckets()) showLeaves(bucket, hidden, lit, color);
  }

  /** Free every mesh it holds, the box it stands in with among them. */
  dispose(): void {
    this.isDisposed = true;
    disposeMesh(this.box);
    for (const bucket of this.buckets()) bucket.mesh.dispose();
    this.drawn.forEach(({ mesh }) => disposeMesh(mesh));
    this.kept.forEach(disposeMesh);
    this.items.clear();
    this.drawn.clear();
    this.kept.clear();
    this.boxes = null;
  }

  private fail(key: string, lod: string, reason: unknown): void {
    console.warn(`the mesh of ${key} at ${lod} could not be loaded; it stays as it is drawn`, reason);
    this.failed.add(key);
    this.settled(key);
    this.changed();
  }

  private settled(key: string): void {
    this.first.delete(key);
  }

  private draw(key: string, lod: string, mesh: ItemMesh): void {
    const before = this.drawn.get(key);
    this.drawn.set(key, { lod, mesh });
    if (before) this.retire(`${key}|${before.lod}`, before.mesh);
    // Only this item's bucket, and the boxes where it was one of them.
    this.items.get(key)?.mesh.dispose();
    const made = itemBucket(this.scene.doc, this.scene.leaves, key, mesh);
    if (made) this.items.set(key, made);
    if (!before) {
      this.boxes?.mesh.dispose();
      this.boxes = boxBucket(this.scene.doc, this.scene.leaves, new Set(this.drawn.keys()), this.box);
    }
    this.settled(key);
    if (this.shown) this.show(this.shown, this.color);
    this.changed();
  }

  private retire(tag: string, mesh: ItemMesh): void {
    this.kept.set(tag, mesh);
    while (this.kept.size > this.keep) {
      const [oldest, dropped] = this.kept.entries().next().value as [string, ItemMesh];
      this.kept.delete(oldest);
      disposeMesh(dropped);
    }
  }
}
