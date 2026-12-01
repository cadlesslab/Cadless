/** Frames the model when it mounts and on resize, and applies named-view /
 * fit / reset commands, using drei's Bounds API. Must render inside <Bounds>.
 * A named view orients the camera along the view direction, then Bounds frames
 * the model (works for ortho + perspective). */
import { useBounds } from "@react-three/drei";
import { useThree } from "@react-three/fiber";
import { type RefObject, useEffect } from "react";
import * as THREE from "three";

import { modelBox } from "./drawnBox";
import { VIEW_DIRECTIONS, type ViewName } from "./math";
import { useViewport } from "./viewportStore";

/** Frames the model when it mounts and again whenever the canvas, the camera or
 * the controls change, as `<Bounds fit clip observe>` would, but by `modelBox`:
 * drei's own refresh boxes each geometry's box turned by its placement, which
 * for a part placed again at a turn is wider than what it draws, so the model
 * is framed too small. A passive effect, so it runs after
 * Bounds' own first refresh, which clears the camera's goal. */
export function FitToModel({ modelRef }: { modelRef: RefObject<THREE.Group> }) {
  const bounds = useBounds();
  const size = useThree((s) => s.size);
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls);

  useEffect(() => {
    const box = modelBox(modelRef.current);
    if (!box) return;
    bounds.refresh(box).reset().fit();
    bounds.clip();
  }, [size, camera, controls, bounds, modelRef]);

  return null;
}

export function ViewCommands({ modelRef }: { modelRef: RefObject<THREE.Group> }) {
  const bounds = useBounds();
  const command = useViewport((s) => s.command);
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as { target?: THREE.Vector3; update?: () => void } | null;

  useEffect(() => {
    if (!command) return;
    const box = modelBox(modelRef.current);
    if (!box) return;

    if (command.kind === "fit") {
      bounds.refresh(box).clip().fit();
      return;
    }
    // named view (or reset -> iso): orient the camera, then frame.
    const view: ViewName = command.kind === "reset" ? "iso" : command.view ?? "iso";
    const center = box.getCenter(new THREE.Vector3());
    const [dx, dy, dz] = VIEW_DIRECTIONS[view];
    const dir = new THREE.Vector3(dx, dy, dz).normalize();
    camera.position.copy(center).addScaledVector(dir, 100);
    camera.up.set(0, 1, 0);
    camera.lookAt(center);
    if (controls?.target) {
      controls.target.copy(center);
      controls.update?.();
    }
    bounds.refresh(box).clip().fit();
  }, [command, modelRef, bounds, camera, controls]);

  return null;
}
