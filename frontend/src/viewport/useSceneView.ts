/** Whether the version open is drawn from its scene, and the scene if so.
 *
 * Only where it can be drawn as well as the files would draw it: a version of
 * this machine's, with no motion to play (the player moves a group per part,
 * which an instance has not), whose stored tree places exactly its parts.
 * Everything else, a version with no stored tree among them, is drawn as it
 * always was. While the scene is asked for, `pending` holds the drawing back,
 * so a nested version does not load its whole-assembly file only to drop it. */
import { useEffect, useState } from "react";

import { getScene, hasAssemblyMotion, listedParts, type Version } from "../api";
import type { SceneView } from "./InstancedScene";
import { leafParts, sceneLeaves } from "./scene";

/** What the viewer draws: nothing, a loading note while the scene is asked for,
 * the scene, or the version's files as always. */
export function viewerDrawing(
  hasFiles: boolean,
  scene: { view: SceneView | null; pending: boolean },
): "nothing" | "loading" | "scene" | "files" {
  if (!hasFiles) return "nothing";
  if (scene.pending) return "loading";
  return scene.view ? "scene" : "files";
}

export function useSceneView(version: Version | null, previewing: boolean): { view: SceneView | null; pending: boolean } {
  const asks = version !== null && !previewing && !version.unverified && !hasAssemblyMotion(version) && listedParts(version).length > 1;
  const id = asks ? version.id : null;
  const [answer, setAnswer] = useState<{ id: number; view: SceneView | null } | null>(null);

  useEffect(() => {
    if (id === null) return;
    let alive = true;
    getScene(id)
      .then((doc) => {
        if (!alive) return;
        const leaves = sceneLeaves(doc);
        const ordinals = leaves ? leafParts(doc, leaves, listedParts(version!)) : null;
        setAnswer({ id, view: leaves && ordinals ? { doc, leaves, ordinals } : null });
      })
      // No scene -- none stored, one too large, one this cannot read, or none
      // to be had now -- is drawn the way it always was.
      .catch(() => alive && setAnswer({ id, view: null }));
    return () => {
      alive = false;
    };
    // The parts are the version's, which does not change while it is open.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  if (id === null) return { view: null, pending: false };
  if (answer?.id !== id) return { view: null, pending: true };
  return { view: answer.view, pending: false };
}
