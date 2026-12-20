/** The instanced model of a scene, made with the first render so its boxes are
 * drawn, framed and measured from the first commit, and freed with the mount.
 *
 * Made in the state's own initialiser rather than in an effect: what frames
 * the model and what measures it read it once, when they mount beside it, and
 * an empty first commit would leave the camera where the last model put it. */
import { useEffect, useState } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { mergeGeometries, mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";

import { meshUrl } from "../api";
import type { SceneView } from "./InstancedScene";
import { InstancedModel, type LoadMesh } from "./instancedModel";
import { itemMesh, lodFor, type ItemMesh } from "./scene";
import { viewportStore } from "./viewportStore";

/** How close two vertices may lie and be welded into one. */
const WELD_TOLERANCE = 1e-4;
/** The colour of the box standing in for an item until its mesh arrives: a
 * neutral grey, distinct from any part's own colour. */
export const STAND_IN_COLOR = 0x9aa4b2;

export function loadItemMesh(key: string, lod: string): Promise<ItemMesh | null> {
  return new GLTFLoader()
    .loadAsync(meshUrl(key, lod))
    .then((gltf) => itemMesh(gltf.scene, (g, groups) => mergeGeometries(g, groups), (g) => mergeVertices(g, WELD_TOLERANCE)));
}

function made(view: SceneView, load: LoadMesh, changed: () => void): InstancedModel {
  const box: ItemMesh = {
    geometry: new THREE.BoxGeometry(1, 1, 1),
    materials: [new THREE.MeshStandardMaterial({ color: STAND_IN_COLOR })],
  };
  return new InstancedModel(view, box, load, changed);
}

/** The model of `view` and how many times what it draws has changed. */
export function useInstancedModel(view: SceneView, load: LoadMesh = loadItemMesh): { model: InstancedModel; revision: number } {
  const [revision, setRevision] = useState(0);
  const changed = () => setRevision((n) => n + 1);
  const [model, setModel] = useState(() => made(view, load, changed));
  // Another scene is another model.
  if (model.view !== view) setModel(made(view, load, changed));

  useEffect(() => {
    // A mount run twice frees the model the first time: the second makes another.
    if (model.disposed) {
      setModel(made(model.view, load, changed));
      return;
    }
    for (const key of new Set(model.view.leaves.map((leaf) => leaf.item))) {
      const lod = lodFor(0, Object.keys(model.view.doc.items[key]?.mesh ?? {}));
      if (lod) model.want(key, lod);
    }
    return () => {
      model.dispose();
      viewportStore.modelChanged(false);
    };
    // The loader and the callback are the mount's own.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model]);

  // Once what is drawn changes, whatever applies itself to the model's meshes
  // -- its appearance, a section, a count -- does so again.
  useEffect(() => {
    if (!model.disposed) viewportStore.modelChanged(!model.ready());
  }, [model, revision]);

  return { model, revision };
}
