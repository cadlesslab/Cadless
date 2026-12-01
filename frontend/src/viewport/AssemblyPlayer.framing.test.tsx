/** Where the camera goes while an assembly plays apart and back together.
 *
 * There is no WebGL here, so drei's `<Bounds>` is stood in for by the part of it
 * the player asks of it, applied at once rather than animated: a perspective
 * `fit` is drei's `reset` — the camera put on the line from the box's centre
 * through where it stands, at the distance that fits the box — and an
 * orthographic `fit` changes only the zoom. That is the arithmetic drei's own
 * Bounds does. The orbit controls aim the camera at their target, as the real
 * ones do on every update; the player's own moves are stepped through to their
 * end. */
import { act, render } from "@testing-library/react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const FOV = 50;
const MARGIN = 1.25;

let frame: ((state: unknown, delta: number) => void) | null = null;
let camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
let controls: THREE.EventDispatcher<{ start: object }> & { target: THREE.Vector3; maxDistance: number; update: () => void };
// What the player asked drei to move or aim, which it must not on a perspective
// camera: drei's move tilts the camera's up while it runs.
let asked: string[] = [];

function standInBounds() {
  const box = new THREE.Box3();
  const ortho = () => (camera as THREE.OrthographicCamera).isOrthographicCamera === true;
  const getSize = () => {
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const largest = Math.max(size.x, size.y, size.z);
    if (ortho()) return { box, size, center, distance: MARGIN * largest * 4 };
    const perspective = camera as THREE.PerspectiveCamera;
    const fitHeight = largest / (2 * Math.atan((Math.PI * perspective.fov) / 360));
    const fitWidth = fitHeight / perspective.aspect;
    return { box, size, center, distance: MARGIN * Math.max(fitHeight, fitWidth) };
  };
  const api = {
    getSize,
    refresh(object?: THREE.Box3) {
      if (object) box.copy(object);
      return api;
    },
    clip() {
      const { distance } = getSize();
      camera.near = distance / 100;
      camera.far = distance * 100;
      camera.updateProjectionMatrix();
      controls.maxDistance = distance * 10;
      return api;
    },
    reset() {
      const { center, distance } = getSize();
      const direction = camera.position.clone().sub(center).normalize();
      camera.position.copy(center).addScaledVector(direction, distance);
      controls.target.copy(center);
      camera.lookAt(center);
      return api;
    },
    fit() {
      // drei: "For non-orthographic cameras, fit should behave exactly like reset".
      if (!ortho()) return api.reset();
      // Orthographic: the zoom that fits the box's corners as seen from where the
      // camera stands, looking where it looks.
      const view = camera as THREE.OrthographicCamera;
      const toCamera = new THREE.Matrix4()
        .lookAt(view.position, controls.target, view.up)
        .setPosition(view.position)
        .invert();
      let height = 0;
      let width = 0;
      for (const x of [box.min.x, box.max.x])
        for (const y of [box.min.y, box.max.y])
          for (const z of [box.min.z, box.max.z]) {
            const corner = new THREE.Vector3(x, y, z).applyMatrix4(toCamera);
            height = Math.max(height, Math.abs(corner.y));
            width = Math.max(width, Math.abs(corner.x));
          }
      view.zoom = Math.min((view.top - view.bottom) / (2 * height), (view.right - view.left) / (2 * width)) / MARGIN;
      view.updateProjectionMatrix();
      return api;
    },
    moveTo(position: THREE.Vector3) {
      asked.push("moveTo");
      camera.position.copy(position);
      return api;
    },
    lookAt({ target }: { target: THREE.Vector3 }) {
      asked.push("lookAt");
      controls.target.copy(target);
      camera.lookAt(target);
      return api;
    },
  };
  return api;
}

let bounds: ReturnType<typeof standInBounds>;

vi.mock("@react-three/fiber", () => ({
  useFrame: (callback: (state: unknown, delta: number) => void) => {
    frame = callback;
  },
  useThree: (select: (state: unknown) => unknown) => select({ camera, controls, invalidate: () => {} }),
}));
vi.mock("@react-three/drei", () => ({ useBounds: () => bounds }));

import { expectDrawn, turnedPegs } from "../test/turnedPegs";
import { AssemblyPlayer } from "./AssemblyPlayer";
import { parseMotion } from "./assemblyMotion";
import { viewportStore } from "./viewportStore";

/** A unit cube centred at `x` inside a part's own group. */
function part(x: number): THREE.Group {
  const group = new THREE.Group();
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial());
  mesh.position.set(x, 0, 0);
  group.add(mesh);
  return group;
}

// Two cubes side by side, spanning x from -0.5 to 1.5, the second leaving
// upward (CAD +Z is scene +Y): apart, the extent's centre rises above the one
// the reader was looking at.
function mount() {
  const model = new THREE.Group();
  const [p0, p1] = [part(0), part(1)];
  model.add(p0, p1);
  const motion = parseMotion(
    { order: [0, 1], releases: [[], [0, 0, 1]], stretch: [1, 1], explode_fraction: 0.35, travel: [0, 1.5] },
    [0, 1],
  )!;
  return render(
    <AssemblyPlayer
      motion={motion}
      modelRef={{ current: model }}
      partGroups={{ current: new Map([[0, p0], [1, p1]]) }}
      onApartBox={() => {}}
    />,
  );
}

/** Where the reader looks from, as a unit direction out of what they look at. */
function viewDirection(): THREE.Vector3 {
  return camera.position.clone().sub(controls.target).normalize();
}

/** Puts the parts at `position`, and lets a move it sets off run `seconds`. */
function playTo(position: number, seconds = 5) {
  act(() => viewportStore.setAssemblyPosition(position));
  frame?.(null, 0.016);
  frame?.(null, seconds);
}

/** A press, move or release of the mouse at `x` across the controls' element. */
function pointer(element: HTMLElement, type: string, x: number) {
  const event = new MouseEvent(type, { clientX: x, clientY: 300, button: 0, bubbles: true });
  Object.defineProperties(event, { pointerId: { value: 1 }, pointerType: { value: "mouse" } });
  element.dispatchEvent(event);
}

/** A front view asked for, which drei frames by moving the camera in along the
 * line to the model's centre, from 30 to 5, over a second. Its move stops where
 * it stands if its box is refreshed or the reader takes hold of the camera, as
 * drei's does. `step` runs a frame: the player, then drei. */
function askForTheFrontView() {
  const center = new THREE.Vector3(0.5, 0, 0);
  const along = (distance: number) => center.clone().add(new THREE.Vector3(0, 0, distance));
  let k = 0;
  let moving = true;
  const refresh = bounds.refresh;
  bounds.refresh = (object?: THREE.Box3) => {
    moving = false;
    return refresh(object);
  };
  controls.addEventListener("start", () => {
    moving = false;
  });
  act(() => viewportStore.view("front"));
  controls.target.copy(center);
  camera.position.copy(along(30));
  controls.update();
  const step = () => {
    frame?.(null, 1 / 60);
    if (!moving || k >= 1) return;
    k = Math.min(1, k + 1 / 60);
    camera.position.copy(along(30 - 25 * k));
    controls.update();
  };
  return { along, step };
}

/** `seconds` of frames at sixty a second, the controls updating first on each, as
 * drei's do. */
function run(orbit: OrbitControls, seconds: number) {
  for (let i = 0; i < seconds * 60; i += 1) {
    orbit.update();
    frame?.(null, 1 / 60);
  }
}

beforeEach(() => {
  frame = null;
  asked = [];
  camera = new THREE.PerspectiveCamera(FOV, 1.5, 0.1, 1000);
  controls = Object.assign(new THREE.EventDispatcher<{ start: object }>(), {
    target: new THREE.Vector3(0.5, 0, 0),
    maxDistance: Infinity,
    update: () => camera.lookAt(controls.target),
  });
  camera.position.set(3.5, 3, 3);
  camera.lookAt(controls.target);
  bounds = standInBounds();
});

afterEach(() => {
  act(() => viewportStore.setAssemblyPosition(0));
});

describe("AssemblyPlayer framing", () => {
  it("keeps the reader's angle while it widens to the parts apart", () => {
    mount();
    const before = viewDirection();

    playTo(1);

    expect(viewDirection().angleTo(before)).toBeLessThan(1e-6);
    // Aimed at the parts apart — 3 units up, so x -0.5..1.5, y -0.5..3.5,
    // z -0.5..0.5 — from the distance that fits their largest side, 4.
    expect(controls.target.distanceTo(new THREE.Vector3(0.5, 1.5, 0))).toBeLessThan(1e-6);
    const fitHeight = 4 / (2 * Math.atan((Math.PI * FOV) / 360));
    const fits = MARGIN * Math.max(fitHeight, fitHeight / (camera as THREE.PerspectiveCamera).aspect);
    expect(camera.position.distanceTo(controls.target)).toBeCloseTo(fits, 6);
  });

  it("goes back to where the reader was once the parts are together again", () => {
    mount();
    const position = camera.position.clone();
    const target = controls.target.clone();

    playTo(1);
    playTo(0);

    expect(camera.position.distanceTo(position)).toBeLessThan(1e-6);
    expect(controls.target.distanceTo(target)).toBeLessThan(1e-6);
  });

  it("comes back to what the parts draw where they share one geometry placed at a turn", () => {
    const { model: pegs, drawn } = turnedPegs();
    // Each placed peg in a part group of its own, as the viewer moves parts.
    const model = new THREE.Group();
    const groups = new Map(
      [...pegs.children].map((peg, i) => {
        const part = new THREE.Group().add(peg);
        model.add(part);
        return [i, part] as [number, THREE.Group];
      }),
    );
    const motion = parseMotion(
      {
        order: [0, 1, 2],
        releases: [[], [0, 0, 1], [0, 0, 1]],
        stretch: [1, 1, 1],
        explode_fraction: 0.35,
        travel: [0, 1.5, 1.5],
      },
      [0, 1, 2],
    )!;
    const given: THREE.Box3[] = [];
    const refresh = bounds.refresh;
    bounds.refresh = (object?: THREE.Box3) => {
      if (object) given.push(object.clone());
      return refresh(object);
    };
    render(
      <AssemblyPlayer
        motion={motion}
        modelRef={{ current: model }}
        partGroups={{ current: groups }}
        onApartBox={() => {}}
      />,
    );

    playTo(1);
    playTo(0);

    // The last box it frames by is the model home.
    expectDrawn(given.at(-1)!, drawn);
  });

  it("zooms an orthographic camera back to the model once the parts are home", () => {
    camera = new THREE.OrthographicCamera(-3, 3, 2, -2, 0.1, 1000);
    camera.position.set(3.5, 3, 3);
    camera.lookAt(controls.target);
    bounds = standInBounds();
    // The fit the viewer makes of the model as it loads.
    bounds.refresh(new THREE.Box3(new THREE.Vector3(-0.5, -0.5, -0.5), new THREE.Vector3(1.5, 0.5, 0.5))).fit();
    const zoom = camera.zoom;
    mount();

    playTo(1);
    // The parts out need the wider view, or there is nothing to come back from.
    expect(camera.zoom).toBeLessThan(zoom);
    playTo(0);

    expect(camera.zoom).toBeCloseTo(zoom, 9);
  });

  it("still comes back if the reader moved the camera or asked for a view before the parts left", () => {
    mount();
    controls.dispatchEvent({ type: "start" });
    act(() => viewportStore.view("top"));
    const position = camera.position.clone();
    const target = controls.target.clone();

    playTo(1);
    playTo(0);

    expect(camera.position.distanceTo(position)).toBeLessThan(1e-6);
    expect(controls.target.distanceTo(target)).toBeLessThan(1e-6);
  });

  it("leaves a view the reader asked for while apart", () => {
    mount();
    playTo(1);
    // Asking for a view moves the camera; here it is moved by hand.
    act(() => viewportStore.view("top"));
    camera.position.set(0.5, 6, 0.001);
    controls.target.set(0.5, 1.5, 0);
    const theirs = camera.position.clone();

    playTo(0);

    expect(camera.position.distanceTo(theirs)).toBeLessThan(1e-6);
  });

  it("leaves an orthographic view the reader asked for while apart", () => {
    camera = new THREE.OrthographicCamera(-3, 3, 2, -2, 0.1, 1000);
    camera.position.set(3.5, 3, 3);
    camera.lookAt(controls.target);
    bounds = standInBounds();
    bounds.refresh(new THREE.Box3(new THREE.Vector3(-0.5, -0.5, -0.5), new THREE.Vector3(1.5, 0.5, 0.5))).fit();
    mount();
    playTo(1);
    // Asking for a view sets the zoom; here it is set by hand.
    act(() => viewportStore.view("top"));
    camera.zoom = 0.37;
    camera.updateProjectionMatrix();

    playTo(0);

    expect(camera.zoom).toBeCloseTo(0.37, 9);
  });

  it("moves a perspective camera itself rather than through drei's move", () => {
    mount();
    playTo(1);
    playTo(0);

    expect(asked).toEqual([]);
  });

  it("comes back though the reader's last drag still carried the camera on as the parts left", () => {
    // The viewport's controls are damped: let go of, they carry the camera on.
    const element = document.createElement("div");
    Object.defineProperty(element, "clientHeight", { value: 600 });
    element.setPointerCapture = () => {};
    element.releasePointerCapture = () => {};
    document.body.appendChild(element);
    const orbit = new OrbitControls(camera, element);
    orbit.target.copy(controls.target);
    orbit.enableDamping = true;
    orbit.update();
    controls = orbit as unknown as typeof controls;
    mount();
    pointer(element, "pointerdown", 300);
    pointer(element, "pointermove", 330);
    pointer(element, "pointerup", 330);

    act(() => viewportStore.setAssemblyPosition(1));
    // Where the reader was as the parts left: on that frame the controls move
    // the camera on before the player looks.
    orbit.update();
    const position = camera.position.clone();
    const target = orbit.target.clone();
    frame?.(null, 1 / 60);
    run(orbit, 2);
    act(() => viewportStore.setAssemblyPosition(0));
    run(orbit, 2);

    expect(camera.position.distanceTo(position)).toBeLessThan(1e-4);
    expect(orbit.target.distanceTo(target)).toBeLessThan(1e-4);
    orbit.dispose();
    element.remove();
  });

  it("lets go of the camera the moment the reader takes hold of it", () => {
    mount();
    playTo(1, 0.2);
    controls.dispatchEvent({ type: "start" });
    camera.position.set(-4, 1, 2);
    const theirs = camera.position.clone();

    frame?.(null, 5);

    expect(camera.position.distanceTo(theirs)).toBeLessThan(1e-6);
  });

  it("lets go of the camera the moment the reader asks for a view", () => {
    mount();
    playTo(1, 0.2);
    // Asking for a view moves the camera; here it is moved by hand.
    act(() => viewportStore.view("top"));
    camera.position.set(0.5, 6, 0.001);
    controls.target.set(0.5, 1.5, 0);
    const theirs = camera.position.clone();

    frame?.(null, 5);

    expect(camera.position.distanceTo(theirs)).toBeLessThan(1e-6);
  });

  it("lets drei finish framing a view the reader asked for before it widens from it", () => {
    mount();
    const { along, step } = askForTheFrontView();
    step();
    step();

    act(() => viewportStore.setAssemblyPosition(1));
    for (let i = 0; i < 150; i += 1) step();
    act(() => viewportStore.setAssemblyPosition(0));
    for (let i = 0; i < 90; i += 1) step();

    expect(camera.position.distanceTo(along(5))).toBeLessThan(1e-6);
  });

  it("leaves the camera to a reader who takes hold of it while drei is still framing", () => {
    mount();
    const { step } = askForTheFrontView();
    step();
    act(() => viewportStore.setAssemblyPosition(1));
    step();
    controls.dispatchEvent({ type: "start" });
    camera.position.set(-4, 1, 2);
    const theirs = camera.position.clone();

    // Neither widened over the reader's hold, nor brought back from it.
    for (let i = 0; i < 90; i += 1) step();
    expect(camera.position.distanceTo(theirs)).toBeLessThan(1e-6);
    act(() => viewportStore.setAssemblyPosition(0));
    for (let i = 0; i < 90; i += 1) step();
    expect(camera.position.distanceTo(theirs)).toBeLessThan(1e-6);
  });

  it("takes the reader's view, not the camera on its way back, if the parts leave again", () => {
    mount();
    const position = camera.position.clone();
    playTo(1);
    // Home, and out again before the camera has finished coming back.
    playTo(0, 0.2);
    playTo(1);
    playTo(0);

    expect(camera.position.distanceTo(position)).toBeLessThan(1e-6);
  });

  it("leaves the reader's own view alone if they moved the camera while apart", () => {
    mount();
    playTo(1);
    // The reader takes hold of the camera and puts it somewhere of their own.
    controls.dispatchEvent({ type: "start" });
    camera.position.set(-4, 1, 2);
    controls.target.set(0, 0.5, 0);
    const theirs = camera.position.clone();

    playTo(0);

    expect(camera.position.distanceTo(theirs)).toBeLessThan(1e-6);
  });
});
