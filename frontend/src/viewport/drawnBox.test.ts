import * as THREE from "three";
import { afterEach, describe, expect, it, vi } from "vitest";

import { bakedBox, corners, expectDrawn, turnedPegs } from "../test/turnedPegs";
import { drawnBox } from "./drawnBox";

afterEach(() => {
  vi.restoreAllMocks();
});

describe("drawnBox", () => {
  it("boxes a shared round part placed at a turn by what it draws", () => {
    const { model, drawn } = turnedPegs();

    expectDrawn(drawnBox(model), drawn);
  });

  it("boxes a round part at a small turn about its own axis by its points", () => {
    const mesh = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.5, 4, 48));
    mesh.rotation.set(0, 0.05, 0);
    const model = new THREE.Group().add(mesh);

    expectDrawn(drawnBox(model), bakedBox(model));
  });

  it("boxes a part whose placement keeps the axes as a baked copy of it would be", () => {
    const geometry = new THREE.BoxGeometry(1, 2, 3);
    const mesh = new THREE.Mesh(geometry);
    // A quarter turn about y written exactly, scaled and moved.
    mesh.matrixAutoUpdate = false;
    mesh.matrix.set(0, 0, 2, 5, 0, 2, 0, 0, -2, 0, 0, 0, 0, 0, 0, 1);
    const model = new THREE.Group().add(mesh);
    model.updateMatrixWorld(true);
    const baked = geometry.clone().applyMatrix4(mesh.matrixWorld);
    baked.computeBoundingBox();

    expect(corners(drawnBox(model))).toEqual(corners(baked.boundingBox!));
  });

  it("boxes a part under a quarter turn written in floats by its geometry's box, as placed", () => {
    const geometry = new THREE.BoxGeometry(0.5, 0.5, 0.5);
    // Kept wider than the points, so the box shows which of the two was read.
    geometry.boundingBox = new THREE.Box3(new THREE.Vector3(-1, -2, -3), new THREE.Vector3(1, 2, 3));
    const mesh = new THREE.Mesh(geometry);
    mesh.position.set(4, 0, 0);
    const root = new THREE.Group().add(mesh);
    // A file's own turn from Z up to Y up, as it is written: y goes to -z, z to y.
    root.quaternion.set(-0.7071067811865475, 0, 0, 0.7071067811865475);

    const box = drawnBox(root);

    corners(box).forEach((c, i) => expect(c).toBeCloseTo([3, -3, -2, 5, 3, 2][i], 5));
  });

  it("boxes a part squashed two axes onto one by its points", () => {
    // A round disk in x and y, both sent onto x: it reaches the square root of two.
    const mesh = new THREE.Mesh(new THREE.CircleGeometry(1, 64));
    mesh.matrixAutoUpdate = false;
    mesh.matrix.set(1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1);

    expect(drawnBox(new THREE.Group().add(mesh)).max.x).toBeCloseTo(Math.SQRT2, 6);
  });

  it("boxes an instanced mesh by every instance it draws, as three does", () => {
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), undefined, 3);
    [0, 10, 20].forEach((x, i) => mesh.setMatrixAt(i, new THREE.Matrix4().makeTranslation(x, 0, 0)));
    const placed = new THREE.Group().add(mesh);
    placed.position.set(5, -2, 1);
    placed.rotation.set(0.4, 0.2, 0.9);
    const model = new THREE.Group().add(placed);

    expect(corners(drawnBox(model))).toEqual(corners(new THREE.Box3().setFromObject(model)));
  });

  it("boxes a turned morphed mesh by its points as the morph now moves them", () => {
    const geometry = new THREE.BoxGeometry(1, 1, 1);
    const along = new THREE.Float32BufferAttribute(new Float32Array(geometry.getAttribute("position").count * 3), 3);
    for (let i = 0; i < along.count; i++) along.setX(i, 5);
    geometry.morphAttributes.position = [along];
    geometry.morphTargetsRelative = true;
    const mesh = new THREE.Mesh(geometry);
    mesh.rotation.set(0.3, 0.5, 0.7);
    const model = new THREE.Group().add(mesh);
    drawnBox(model);
    mesh.morphTargetInfluences = [1];
    const moved = new THREE.Group().add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1).translate(5, 0, 0)));
    moved.children[0].rotation.copy(mesh.rotation);

    expectDrawn(drawnBox(model), bakedBox(moved));
  });

  it("reads no point again to box a model that has not changed", () => {
    const { model } = turnedPegs();
    drawnBox(model);
    const read = vi.spyOn(THREE.Vector3.prototype, "fromBufferAttribute");

    drawnBox(model);

    expect(read).not.toHaveBeenCalled();
  });

  it("boxes a part that has moved where it now is", () => {
    const { model, drawn } = turnedPegs(1);
    drawnBox(model);

    model.children[0].position.x += 3;

    const box = drawnBox(model);
    expect(box.min.x).toBeCloseTo(drawn.min.x + 3, 6);
    expect(box.max.x).toBeCloseTo(drawn.max.x + 3, 6);
  });

  it("boxes a part whose geometry has been replaced by the new geometry", () => {
    const { model } = turnedPegs(1);
    drawnBox(model);

    (model.children[0].children[0] as THREE.Mesh).geometry = new THREE.CylinderGeometry(1, 1, 6, 48);

    expectDrawn(drawnBox(model), bakedBox(model));
  });

  it("boxes a part whose points have changed by its new points", () => {
    const { model } = turnedPegs(1);
    drawnBox(model);
    const mesh = model.children[0].children[0] as THREE.Mesh;
    const position = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;

    for (let i = 0; i < position.count; i++) position.setY(i, position.getY(i) * 2);
    position.needsUpdate = true;

    expectDrawn(drawnBox(model), bakedBox(model));
  });

  it("is empty for a model that draws nothing", () => {
    expect(drawnBox(new THREE.Group().add(new THREE.Group())).isEmpty()).toBe(true);
  });
});
