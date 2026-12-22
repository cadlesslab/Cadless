import * as THREE from "three";
import { afterEach, describe, expect, it } from "vitest";

import {
  firstDrawnHit,
  firstDrawnHitOn,
  partUnder,
  pickedPart,
  picturesTheModel,
  followPartView,
  restorePart,
  showPart,
  showsModelAsItIs,
} from "./partView";
import { viewportStore } from "./viewportStore";

const BLUE = new THREE.Color(0x0000ff);

function part(color = 0x808080): { group: THREE.Group; material: THREE.MeshStandardMaterial } {
  const material = new THREE.MeshStandardMaterial({ color, emissive: 0x111111 });
  const group = new THREE.Group().add(new THREE.Mesh(new THREE.BoxGeometry(), material));
  return { group, material };
}

afterEach(() => viewportStore.resetParts());

/** What the store says: hidden `hidden`, picked out `lit`, selected `selected`. */
function view(hidden: number[], lit: number[] = [], selected: number | null = null) {
  return { hiddenParts: hidden, highlightedParts: lit, selectedPart: selected };
}

describe("showPart", () => {
  it("draws only the parts a chapter being played shows", () => {
    const a = part();
    const b = part();
    showPart(a.group, 0, { ...view([]), chapterParts: [1] }, BLUE);
    showPart(b.group, 1, { ...view([]), chapterParts: [1] }, BLUE);
    expect(a.group.visible).toBe(false);
    expect(b.group.visible).toBe(true);
  });

  it("hides a part the list hid and shows the rest", () => {
    const a = part();
    const b = part();
    showPart(a.group, 0, view([0]), BLUE);
    showPart(b.group, 1, view([0]), BLUE);
    expect(a.group.visible).toBe(false);
    expect(b.group.visible).toBe(true);
  });

  it("lights the part picked out, and puts it back exactly as it was", () => {
    const a = part();
    showPart(a.group, 0, view([], [0]), BLUE);
    expect(a.material.emissive.getHex()).toBe(0x0000ff);

    showPart(a.group, 0, view([]), BLUE);
    expect(a.material.emissive.getHex()).toBe(0x111111);
    expect(a.material.emissiveIntensity).toBe(1);
  });

  it("puts a part back as it was loaded when it goes away", () => {
    const a = part();
    showPart(a.group, 0, view([0], [0]), BLUE);
    restorePart(a.group);
    expect(a.group.visible).toBe(true);
    expect(a.material.emissive.getHex()).toBe(0x111111);
  });

  it("leaves a material that cannot glow as it is", () => {
    const material = new THREE.MeshBasicMaterial();
    const group = new THREE.Group().add(new THREE.Mesh(new THREE.BoxGeometry(), material));
    expect(() => showPart(group, 0, view([], [0]), BLUE)).not.toThrow();
  });

  it("lights every part of a group picked out, and only those", () => {
    const [a, b, c] = [part(), part(), part()];
    [a, b, c].forEach((p, i) => showPart(p.group, i, view([], [0, 2]), BLUE));
    expect([a, b, c].map((p) => p.material.emissive.getHex())).toEqual([0x0000ff, 0x111111, 0x0000ff]);
  });

  it("lights the selected part while nothing is picked out", () => {
    const a = part();
    showPart(a.group, 4, view([], [], 4), BLUE);
    expect(a.material.emissive.getHex()).toBe(0x0000ff);
  });
});

describe("followPartView", () => {
  it("applies what the store says as it changes, and stops when told", () => {
    const a = part();
    const b = part();
    const groups = new Map<number, THREE.Object3D>([
      [0, a.group],
      [1, b.group],
    ]);
    const stop = followPartView(groups, () => BLUE);

    viewportStore.setPartsHidden([1], true);
    expect(b.group.visible).toBe(false);
    viewportStore.highlightPart(0);
    expect(a.material.emissive.getHex()).toBe(0x0000ff);

    stop();
    viewportStore.setPartsHidden([1], false);
    expect(b.group.visible).toBe(false);
  });

  it("draws only a chapter's parts as soon as the chapter is chosen, and all once it ends", () => {
    const a = part();
    const b = part();
    const groups = new Map<number, THREE.Object3D>([
      [0, a.group],
      [1, b.group],
    ]);
    const stop = followPartView(groups, () => BLUE);

    viewportStore.setChapterParts([1]);
    expect([a.group.visible, b.group.visible]).toEqual([false, true]);
    viewportStore.setChapterParts(null);
    expect([a.group.visible, b.group.visible]).toEqual([true, true]);

    stop();
  });

  it("lights a part as soon as it is selected", () => {
    const a = part();
    const stop = followPartView(new Map([[0, a.group]]), () => BLUE);
    viewportStore.selectPart(0);
    expect(a.material.emissive.getHex()).toBe(0x0000ff);
    stop();
  });
});

describe("firstDrawnHit", () => {
  it("skips a hit on a part that is hidden", () => {
    const hidden = part();
    const shown = part();
    hidden.group.visible = false;
    const hits = [
      { object: hidden.group.children[0], distance: 1 },
      { object: shown.group.children[0], distance: 2 },
    ];
    expect(firstDrawnHit(hits)?.distance).toBe(2);
    expect(firstDrawnHit(hits.slice(0, 1))).toBeUndefined();
  });
});

describe("firstDrawnHitOn", () => {
  it("takes the point from the model's own hits, not from something drawn over it", () => {
    const model = new THREE.Group();
    const cube = new THREE.Group();
    const shown = part();
    model.add(shown.group);
    const hits = [
      { object: new THREE.Mesh(), eventObject: cube, distance: 0 },
      { object: shown.group.children[0], eventObject: model, distance: 5 },
    ];
    expect(firstDrawnHitOn(hits, model)?.distance).toBe(5);
  });
});

describe("showsModelAsItIs", () => {
  it("is true only with no part hidden and none picked out", () => {
    expect(showsModelAsItIs(view([]))).toBe(true);
    expect(showsModelAsItIs(view([1]))).toBe(false);
    expect(showsModelAsItIs(view([], [0]))).toBe(false);
    expect(showsModelAsItIs(view([], [], 0))).toBe(false);
  });
});

describe("picking a part in the canvas", () => {
  // Two parts, each in its own group under the model, the second's mesh nested
  // a level down as a loaded file nests it.
  function scene() {
    const model = new THREE.Group();
    const groups = new Map<number, THREE.Group>();
    const meshes = [0, 1].map((part) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial());
      const group = new THREE.Group();
      group.add(part === 1 ? new THREE.Group().add(mesh) : mesh);
      model.add(group);
      groups.set(part, group);
      return mesh;
    });
    const hit = (object: THREE.Object3D) => ({ object, eventObject: model, distance: 1 });
    return { model, groups, meshes, hit };
  }
  const CLICK = { delta: 0, tool: "none" };

  it("finds the part a mesh nested in its group belongs to", () => {
    const { groups, meshes } = scene();
    expect(partUnder(meshes[1], groups)).toBe(1);
    expect(partUnder(new THREE.Mesh(), groups)).toBeNull();
  });

  it("picks the part a click lands on", () => {
    const { model, groups, meshes, hit } = scene();
    expect(pickedPart([hit(meshes[1]), hit(meshes[0])], model, groups, CLICK)).toBe(1);
  });

  it("picks the part behind a hidden one", () => {
    const { model, groups, meshes, hit } = scene();
    groups.get(1)!.visible = false;
    expect(pickedPart([hit(meshes[1]), hit(meshes[0])], model, groups, CLICK)).toBe(0);
  });

  it("lets go when the click lands on nothing drawn", () => {
    const { model, groups, meshes, hit } = scene();
    groups.forEach((group) => (group.visible = false));
    expect(pickedPart([hit(meshes[0])], model, groups, CLICK)).toBeNull();
  });

  it("is no pick at the end of a drag, or while measuring", () => {
    const { model, groups, meshes, hit } = scene();
    expect(pickedPart([hit(meshes[0])], model, groups, { delta: 2, tool: "none" })).toBe(0);
    expect(pickedPart([hit(meshes[0])], model, groups, { delta: 3, tool: "none" })).toBeUndefined();
    expect(pickedPart([hit(meshes[0])], model, groups, { delta: 0, tool: "measure" })).toBeUndefined();
  });
});

describe("picturesTheModel", () => {
  const asItIs = { hiddenParts: [], highlightedParts: [], selectedPart: null };

  it("takes no picture while boxes stand in for meshes on their way", () => {
    expect(picturesTheModel({ ...asItIs, modelPending: false })).toBe(true);
    expect(picturesTheModel({ ...asItIs, modelPending: true })).toBe(false);
    expect(picturesTheModel({ ...asItIs, hiddenParts: [1], modelPending: false })).toBe(false);
  });
});
