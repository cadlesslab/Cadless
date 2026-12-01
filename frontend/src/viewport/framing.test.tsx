/** The model is framed, measured and sized by what it draws, where its parts
 * share one geometry placed at a turn.
 *
 * There is no WebGL here, so drei's `<Bounds>` is stood in for by what it is
 * asked: the box each refresh is given, and drei's own measure of the model
 * where it is given none. */
import { act, render } from "@testing-library/react";
import { type ReactNode, useLayoutEffect } from "react";
import * as THREE from "three";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { parseGlb } from "../test/glb";
import { bakedBox, expectDrawn, turnedPegs, turnedPegsGlb } from "../test/turnedPegs";

let model: THREE.Object3D = new THREE.Group();
let size = { width: 800, height: 600 };
let camera: THREE.Camera = new THREE.PerspectiveCamera(50, 4 / 3);
let controls: { target: THREE.Vector3; update: () => void } | null = null;
let refreshed: THREE.Box3[] = [];
let asked: string[] = [];

const bounds = {
  refresh(object?: THREE.Box3) {
    // drei takes a box as given, and otherwise measures its own group as three does.
    refreshed.push(object ? object.clone() : new THREE.Box3().setFromObject(model));
    asked.push("refresh");
    return bounds;
  },
  reset: () => (asked.push("reset"), bounds),
  fit: () => (asked.push("fit"), bounds),
  clip: () => (asked.push("clip"), bounds),
};

vi.mock("@react-three/fiber", () => ({
  useThree: (select: (state: unknown) => unknown) => select({ camera, controls, size }),
}));
vi.mock("@react-three/drei", () => ({
  useBounds: () => bounds,
  Html: ({ children }: { children: ReactNode }) => <>{children}</>,
  Line: () => null,
  ContactShadows: () => null,
  Environment: () => null,
  Lightformer: () => null,
}));

import { ModelBox } from "./effects";
import { markerRadius } from "./inspection";
import { Measure } from "./inspectionScene";
import { FitToModel, ViewCommands } from "./ViewCommands";
import { viewportStore } from "./viewportStore";
import { assemblyParts } from "./wholeAssembly";

/** drei's Bounds as it mounts without fit, clip or observe: one refresh of its
 * own measure, in a layout effect, which clears any goal set before it. */
function BoundsMounting({ children }: { children: ReactNode }) {
  useLayoutEffect(() => {
    bounds.refresh();
  }, []);
  return <>{children}</>;
}

function newControls() {
  return { target: new THREE.Vector3(), update: () => {} };
}

beforeEach(() => {
  refreshed = [];
  asked = [];
  size = { width: 800, height: 600 };
  camera = new THREE.PerspectiveCamera(50, 4 / 3);
  controls = newControls();
  // jsdom draws three's elements as unknown tags and says so.
  vi.spyOn(console, "error").mockImplementation(() => {});
});
afterEach(() => {
  viewportStore.setTool("none");
  vi.restoreAllMocks();
});

describe("the model's framing", () => {
  /** The pegs as the viewer draws an engine file holding them: each part lifted
   * out of the file and welded, the placements sharing one geometry. */
  async function engineFile(): Promise<{ scene: THREE.Group; drawn: THREE.Box3 }> {
    const parts = assemblyParts(await parseGlb(turnedPegsGlb()), 3)!;
    const scene = new THREE.Group().add(...parts.objects);
    const drawn = bakedBox(scene);
    // The file is one whose turned pegs three's own box would frame too small.
    const three = new THREE.Box3().setFromObject(scene);
    const widest = Math.max(
      ...three.max.clone().sub(drawn.max).toArray(),
      ...drawn.min.clone().sub(three.min).toArray(),
    );
    expect(widest).toBeGreaterThan(0.1);
    return { scene, drawn };
  }

  it("is fitted to what an engine file of turned shared parts draws when it mounts", async () => {
    const { scene, drawn } = await engineFile();
    model = scene;

    render(<FitToModel modelRef={{ current: scene }} />);

    expect(asked).toEqual(["refresh", "reset", "fit", "clip"]);
    expectDrawn(refreshed[0], drawn);
  });

  it("is fitted to what it draws again when the canvas changes size", async () => {
    const { scene, drawn } = await engineFile();
    model = scene;
    const ref = { current: scene };
    const view = render(<FitToModel modelRef={ref} />);

    size = { width: 400, height: 600 };
    view.rerender(<FitToModel modelRef={ref} />);

    expect(refreshed).toHaveLength(2);
    expectDrawn(refreshed[1], drawn);
  });

  it("is fitted after Bounds' own first refresh, which would undo an earlier fit", () => {
    const { model: pegs, drawn } = turnedPegs();
    model = pegs;

    render(
      <BoundsMounting>
        <FitToModel modelRef={{ current: pegs }} />
      </BoundsMounting>,
    );

    expectDrawn(refreshed.at(-1)!, drawn);
  });

  it("is fitted again when the controls arrive", () => {
    const { model: pegs, drawn } = turnedPegs();
    model = pegs;
    controls = null;
    const ref = { current: pegs };
    const view = render(<FitToModel modelRef={ref} />);

    controls = newControls();
    view.rerender(<FitToModel modelRef={ref} />);

    expect(refreshed).toHaveLength(2);
    expectDrawn(refreshed[1], drawn);
  });

  it("is fitted again when the camera changes", () => {
    const { model: pegs, drawn } = turnedPegs();
    model = pegs;
    const ref = { current: pegs };
    const view = render(<FitToModel modelRef={ref} />);

    camera = new THREE.OrthographicCamera(-1, 1, 1, -1);
    view.rerender(<FitToModel modelRef={ref} />);

    expect(refreshed).toHaveLength(2);
    expectDrawn(refreshed[1], drawn);
  });

  it("is framed by what it draws on a named view", () => {
    const { model: pegs, drawn } = turnedPegs();
    model = pegs;
    render(<ViewCommands modelRef={{ current: pegs }} />);

    act(() => viewportStore.view("front"));

    expectDrawn(refreshed.at(-1)!, drawn);
  });

  it("is fitted to what it draws on the fit command", () => {
    const { model: pegs, drawn } = turnedPegs();
    model = pegs;
    render(<ViewCommands modelRef={{ current: pegs }} />);

    act(() => viewportStore.fit());

    expectDrawn(refreshed.at(-1)!, drawn);
  });
});

describe("what is sized from the model", () => {
  it("is handed the box of what it draws", () => {
    const { model: pegs, drawn } = turnedPegs();
    const onBox = vi.fn();

    render(<ModelBox modelRef={{ current: pegs }} onBox={onBox} />);

    expectDrawn(onBox.mock.calls[0][0], drawn);
  });

  it("sizes the measuring markers by what it draws", () => {
    const { model: pegs, drawn } = turnedPegs(1);
    // Sized by its longest side, which here is one the turn widens.
    expect(new THREE.Box3().setFromObject(pegs).getSize(new THREE.Vector3()).y).toBeGreaterThan(
      Math.max(...drawn.getSize(new THREE.Vector3()).toArray()) + 0.1,
    );
    viewportStore.setTool("measure");
    viewportStore.addMeasurePoint([0, 0, 0]);

    const { container } = render(<Measure modelRef={{ current: pegs }} />);

    const radius = Number(container.querySelector("sphereGeometry")?.getAttribute("args")?.split(",")[0]);
    expect(radius).toBeCloseTo(markerRadius(drawn), 6);
  });
});
