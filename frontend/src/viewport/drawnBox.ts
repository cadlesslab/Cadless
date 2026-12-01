/** The box of a model's geometry as placed, in world space.
 *
 * three's own `Box3.setFromObject` boxes each mesh by its geometry's box carried
 * by the mesh's placement. Where several placements share one geometry — a
 * solid placed several times, written once — and a placement turns it, that is
 * the box of a turned box: wider than the part drawn wherever the part does not
 * reach its box's corners, as a round one does not, so a model framed or
 * sectioned by it comes out a little off. Here a mesh whose placement keeps the
 * axes is boxed that cheap way, which is exact for it to within rounding, and
 * any other is boxed by its points as placed. Hidden parts count, as they do in
 * three's box.
 *
 * A mesh that is instanced, skinned or batched draws more than its geometry's
 * points: it is boxed as three boxes it, by the box three keeps for it, which
 * may be wide. A morphed mesh takes in its morph: by its
 * geometry's box, which three widens to every target, or, where its placement
 * turns it, by its points as the morph moves them.
 *
 * A mesh boxed by its points, unless it is morphed, keeps that box until it
 * moves or its points change, so measuring an unchanged model again — a section offset dragged, the
 * canvas resized — reads no point twice.
 *
 * Rejected: `setFromObject(object, true)`, which walks every point of every
 * mesh, the baked ones included, where only the turned ones need it. */
import * as THREE from "three";

/** An entry this small beside the largest in its column counts as zero: far
 * above what a quarter turn written in floats leaves there, and far below any
 * turn that would move a corner of a box where it shows. */
const ROUNDING = 1e-6;

/** Whether `matrix` takes the three axes onto three different axes, to within
 * rounding: then the box of a box it carries is the box of what it carries,
 * wider on each side by at most twice that rounding times the part's longest
 * side. Counted exactly, no baked part of a file would pass: the file's own
 * turn from Z up to Y up is a quarter turn written in floats, which leaves a
 * trace of rounding where the zeros should be, and every baked part would be
 * boxed by its points. */
function keepsAxes(matrix: THREE.Matrix4): boolean {
  const e = matrix.elements;
  let reached = 0;
  for (const column of [0, 4, 8]) {
    const x = Math.abs(e[column]);
    const y = Math.abs(e[column + 1]);
    const z = Math.abs(e[column + 2]);
    const floor = Math.max(x, y, z) * ROUNDING;
    const onto = (x > floor ? 1 : 0) | (y > floor ? 2 : 0) | (z > floor ? 4 : 0);
    if (onto !== 1 && onto !== 2 && onto !== 4) return false;
    reached |= onto;
  }
  return reached === 7;
}

type Position = THREE.BufferAttribute | THREE.InterleavedBufferAttribute;

interface Walked {
  geometry: THREE.BufferGeometry;
  position: Position;
  version: number;
  placed: THREE.Matrix4;
  box: THREE.Box3;
}

/** Each unmorphed mesh boxed by its points, with what the box was taken from. */
const walked = new WeakMap<THREE.Object3D, Walked>();

function versionOf(position: Position): number {
  return (position as THREE.InterleavedBufferAttribute).isInterleavedBufferAttribute
    ? (position as THREE.InterleavedBufferAttribute).data.version
    : (position as THREE.BufferAttribute).version;
}

/** The box of `node`'s points as placed. A morph's influences can change with
 * nothing else changing, so a morphed mesh's box is not kept. */
function pointsBox(node: THREE.Object3D, geometry: THREE.BufferGeometry, position: Position): THREE.Box3 {
  const morphed = geometry.morphAttributes.position !== undefined && (node as THREE.Mesh).isMesh === true;
  const version = versionOf(position);
  const was = morphed ? undefined : walked.get(node);
  if (
    was &&
    was.geometry === geometry &&
    was.position === position &&
    was.version === version &&
    was.placed.equals(node.matrixWorld)
  ) {
    return was.box;
  }
  const box = new THREE.Box3();
  const point = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    if (morphed) (node as THREE.Mesh).getVertexPosition(i, point);
    else point.fromBufferAttribute(position, i);
    box.expandByPoint(point.applyMatrix4(node.matrixWorld));
  }
  if (!morphed) walked.set(node, { geometry, position, version, placed: node.matrixWorld.clone(), box });
  return box;
}

export function drawnBox(object: THREE.Object3D): THREE.Box3 {
  object.updateWorldMatrix(true, true);
  const box = new THREE.Box3();
  const part = new THREE.Box3();
  object.traverse((node) => {
    const geometry = (node as THREE.Mesh).geometry as THREE.BufferGeometry | undefined;
    const position = geometry?.getAttribute("position") as Position | undefined;
    if (!geometry || !position) return;
    const own = node as THREE.Object3D & { boundingBox?: THREE.Box3 | null; computeBoundingBox?: () => void };
    if (own.boundingBox !== undefined) {
      if (own.boundingBox === null) own.computeBoundingBox?.();
      if (own.boundingBox) box.union(part.copy(own.boundingBox).applyMatrix4(node.matrixWorld));
      return;
    }
    if (keepsAxes(node.matrixWorld)) {
      if (!geometry.boundingBox) geometry.computeBoundingBox();
      box.union(part.copy(geometry.boundingBox!).applyMatrix4(node.matrixWorld));
      return;
    }
    box.union(pointsBox(node, geometry, position));
  });
  return box;
}

/** The drawn box of a model group, or null where the group holds nothing to frame. */
export function modelBox(group: THREE.Object3D | null): THREE.Box3 | null {
  if (!group || group.children.length === 0) return null;
  const box = drawnBox(group);
  return box.isEmpty() ? null : box;
}
