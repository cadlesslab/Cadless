/** Where a part of a version kept in solids is drawn, in the frame its GLB is in.
 *
 * A build kept in solids keeps each distinct solid once, at its own origin, and
 * says of each part which solid it places and where: twelve numbers, three rows
 * of a turn and a move, in millimetres with Z up, as the build placed it. Its
 * GLB is in glTF's frame instead — metres, Y up — turned on its root, so the
 * placement is turned into that frame before it is put on the drawn copy. */
import { listedParts, type PartRef, type Version } from "../api";

/** Metres in a millimetre: glTF is in metres and a build in millimetres. */
const METRES_PER_MM = 0.001;

/** A build's point (x, y, z), Z up, as glTF holds it: (x, z, -y), Y up. */
const TURN = [
  [1, 0, 0],
  [0, 0, 1],
  [0, -1, 0],
];

/** `location` as the 4x4 matrix that places a solid's drawn GLB, column by
 * column as `Matrix4.fromArray` reads one: the turn seen from glTF's frame, and
 * the move turned and in metres. */
export function placementInGltf(location: readonly number[]): number[] {
  const turn = [0, 1, 2].map((row) => location.slice(row * 4, row * 4 + 3));
  const move = [3, 7, 11].map((at) => location[at] * METRES_PER_MM);
  // TURN · turn · TURNᵀ, and TURN · move.
  const turned = TURN.map((row) =>
    [0, 1, 2].map((col) =>
      [0, 1, 2].reduce(
        (sum, k) => sum + row[k] * [0, 1, 2].reduce((s, j) => s + turn[k][j] * TURN[col][j], 0),
        0,
      ),
    ),
  );
  const moved = TURN.map((row) => row.reduce((sum, v, k) => sum + v * move[k], 0));
  const columns: number[] = [];
  for (let col = 0; col < 3; col++) columns.push(turned[0][col], turned[1][col], turned[2][col], 0);
  columns.push(moved[0], moved[1], moved[2], 1);
  return columns;
}

/** The version's parts where it is kept in solids and every solid they place is
 * served; null otherwise, and the version is drawn from its part files as it
 * always was. A part with no placement could only be drawn at a guess, so one
 * is enough for the whole version to be read the old way. An unverified
 * preview is never read this way: its route serves only what a viewer of a
 * package draws, and a package's kept solids are not among them. */
export function keptInSolids(
  version: Pick<Version, "parts" | "kept_parts" | "artifacts" | "unverified">,
): (PartRef & { solid: number; location: number[] })[] | null {
  const parts = listedParts(version);
  if (parts.length === 0 || version.unverified) return null;
  const served = new Set(
    version.artifacts.filter((a) => (a.kind as string) === "solid_glb").map((a) => a.part),
  );
  const placed = parts.filter(
    (p): p is PartRef & { solid: number; location: number[] } =>
      typeof p.solid === "number" &&
      Array.isArray(p.location) &&
      p.location.length === 12 &&
      served.has(p.solid),
  );
  return placed.length === parts.length ? placed : null;
}
