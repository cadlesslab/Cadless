import * as THREE from "three";
import { describe, expect, it } from "vitest";

import type { SceneDocument } from "../api";
import { levelsWanted } from "./InstancedScene";
import { leafParts, sceneLeaves } from "./scene";

/** One 100 mm cube at the origin, served at every level. */
function view() {
  const doc: SceneDocument = {
    scene: 1,
    unit: "mm",
    scale: 1,
    up: "z",
    root: 0,
    items: {
      cube: {
        name: "cube",
        kind: "leaf",
        bbox: [
          [0, 0, 0],
          [100, 100, 100],
        ],
        mesh: { lod0: { bytes: 9 }, lod1: { bytes: 3 }, lod2: { bytes: 1 } },
      },
    },
    nodes: [
      { item: "root", name: "kit", children: [1] },
      { item: "cube", name: "cube", m: new THREE.Matrix4().toArray() },
    ],
  };
  const leaves = sceneLeaves(doc)!;
  return { doc, leaves, ordinals: leafParts(doc, leaves, [{ index: 0, name: "cube", path: [], color: null }])! };
}

/** A camera `metres` from the cube, looking at it. */
function cameraAt(metres: number): THREE.PerspectiveCamera {
  const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
  camera.position.set(0.05, 0.05, 0.05 + metres);
  camera.lookAt(0.05, 0.05, 0.05);
  camera.updateMatrixWorld();
  return camera;
}

describe("levelsWanted", () => {
  it("asks for the finest level near the camera and the coarsest far from it", () => {
    expect(levelsWanted(view(), [], cameraAt(0.2), 800).get("cube")).toBe("lod0");
    expect(levelsWanted(view(), [], cameraAt(20), 800).get("cube")).toBe("lod2");
  });

  it("asks nothing for an item whose every placement is hidden", () => {
    expect(levelsWanted(view(), [0], cameraAt(0.2), 800).has("cube")).toBe(false);
  });
});
