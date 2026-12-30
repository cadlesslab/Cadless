import * as THREE from "three";
import { describe, expect, it } from "vitest";

import type { Version } from "../api";
import { keptInSolids, placementInGltf } from "./placement";

/** A build's point in millimetres, Z up, as a GLB holds it: metres, Y up. */
const asGltf = ([x, y, z]: number[]) => new THREE.Vector3(x, z, -y).multiplyScalar(0.001);

/** `location` applied to a build's point, in the build's frame. */
function placedInBuild(location: number[], [x, y, z]: number[]): number[] {
  return [0, 1, 2].map(
    (r) => location[r * 4] * x + location[r * 4 + 1] * y + location[r * 4 + 2] * z + location[r * 4 + 3],
  );
}

describe("placementInGltf", () => {
  // A quarter turn about Z, then a move of (40, -25, 7) mm.
  const location = [0, -1, 0, 40, 1, 0, 0, -25, 0, 0, 1, 7];

  it("puts a solid's drawn point where the part places it in the build", () => {
    const matrix = new THREE.Matrix4().fromArray(placementInGltf(location));
    for (const point of [
      [0, 0, 0],
      [1, 0, 0],
      [0, 2, 0],
      [3, -4, 5],
    ]) {
      const drawn = asGltf(point).applyMatrix4(matrix);
      const wanted = asGltf(placedInBuild(location, point));
      expect(drawn.distanceTo(wanted)).toBeLessThan(1e-12);
    }
  });
});

describe("keptInSolids", () => {
  const at = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  const parts = [0, 1].map((index) => ({
    index,
    name: "wheel",
    path: [],
    color: null,
    solid: 0,
    location: at,
  }));
  const solid = { kind: "solid_glb", bytes: 1, part: 0 } as unknown as Version["artifacts"][number];

  it("reads a version whose every part places a served solid", () => {
    expect(keptInSolids({ parts, artifacts: [solid] })).toEqual(parts);
  });

  it("reads none where a part has no placement or its solid is not served", () => {
    const unplaced = [parts[0], { index: 1, name: "wheel", path: [], color: null }];
    expect(keptInSolids({ parts: unplaced, artifacts: [solid] })).toBeNull();
    expect(keptInSolids({ parts, artifacts: [] })).toBeNull();
    expect(keptInSolids({ parts: [], artifacts: [solid] })).toBeNull();
  });
});

describe("keptInSolids, of a version kept in solids alone", () => {
  const at = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  const kept = [0, 1, 2].map((index) => ({
    index, name: "wheel", path: [], color: null, solid: index % 2, location: at,
  }));
  const solids = [0, 1].map(
    (part) => ({ kind: "solid_glb", bytes: 1, part }) as unknown as Version["artifacts"][number],
  );

  it("reads the parts it is kept in, which its list of part files cannot hold", () => {
    // It keeps no file of any part, so the server sends `parts` empty and the
    // parts beside it: read from `parts` alone, the version is one piece.
    expect(keptInSolids({ parts: [], kept_parts: kept, artifacts: solids })).toEqual(kept);
  });

  it("reads none while the parts have not been sent, or for an unverified preview", () => {
    expect(keptInSolids({ parts: [], artifacts: solids })).toBeNull();
    expect(keptInSolids({ parts: [], kept_parts: kept, artifacts: solids, unverified: true })).toBeNull();
  });
});
