/** Export format metadata + helpers. Pure / unit-tested. */
import type { ArtifactKind, PartFileKind, Version } from "../api";
import { keptInSolids } from "../viewport/placement";

export const FORMAT_META: Record<ArtifactKind, { label: string; desc: string }> = {
  step: { label: "STEP", desc: "B-Rep — engineering / CAD interchange" },
  stl: { label: "STL", desc: "Mesh — 3D printing" },
  obj: { label: "OBJ", desc: "Mesh — generic interchange" },
  glb: { label: "GLB", desc: "glTF — web / AR viewers" },
};

const ORDER: ArtifactKind[] = ["step", "stl", "obj", "glb"];

/** The artifact kinds actually present on a version, in a stable display order. */
export function availableFormats(version: Version): ArtifactKind[] {
  const present = new Set(version.artifacts.map((a) => a.kind));
  return ORDER.filter((k) => present.has(k));
}

/** Every file of one kind a version holds, in part order.
 *
 * Sorted here rather than trusted from the server: the order decides which name
 * each file is saved under, and a piece saved under another piece's name is a
 * mistake nobody can see afterwards — every file is present and one of them is
 * the wrong shape.
 */
export function partsOf(version: Version, kind: ArtifactKind): Version["artifacts"] {
  return version.artifacts.filter((a) => a.kind === kind).sort((a, b) => a.part - b.part);
}

/** How many parts the model is in, where `kind` holds files for fewer of them;
 * `null` where it holds one for each.
 *
 * Its files, saved as the model's pieces, would then hand over part of the
 * model as all of it. A server older than the count sends none, and the files
 * are then all there is to count.
 */
export function partsHeldIfShort(version: Version, kind: ArtifactKind): number | null {
  const held = version.parts_held ?? 0;
  return partsOf(version, kind).length < held ? held : null;
}

/** What a format chip reads.
 *
 * A model in several pieces says so, because one click then saves several files
 * and a reader who was not told sees a burst of downloads they did not ask for.
 * A format short of the model's parts says how many it holds, before the click
 * that would be refused.
 */
export function chipLabel(version: Version, kind: ArtifactKind): string {
  const count = partsOf(version, kind).length;
  const held = partsHeldIfShort(version, kind);
  if (held !== null) return `${FORMAT_META[kind].label} · ${count} of ${held} parts`;
  return count > 1 ? `${FORMAT_META[kind].label} · ${count} pieces` : FORMAT_META[kind].label;
}

/** How many characters of a part's name go into a file name. See
 * `downloadFilename`. */
const NAME_CHARS = 48;

/** What to save an artifact as. Naming a part gives each piece its own name;
 * without one, the name a whole model has always been saved under.
 *
 * A piece its build named carries that name after its number, so a folder of
 * pieces reads as the parts they are. The number stays: two parts may share a
 * name, and a browser saving a second file of one name tells them apart only by
 * a suffix of its own, which says nothing about which part is which. What a
 * file system will not take in a name is replaced, and a name left with nothing
 * in it is dropped. The name is written composed and cut at `NAME_CHARS`
 * characters, which leaves the whole file name inside the 255 bytes a file
 * system takes even for a script written three bytes to a character — as long
 * as it is stored composed, as most are; one that decomposes every name may
 * take fewer. It is cut by characters rather than by UTF-16 units, so a cut
 * never splits one in two and leaves half of it in the file name. */
export function downloadFilename(
  versionId: number,
  kind: ArtifactKind,
  part?: number,
  name?: string | null,
): string {
  if (part === undefined) return `model_${versionId}.${kind}`;
  const slug = Array.from((name ?? "").normalize("NFC").replace(/[\\/:*?"<>|\s]+/g, "_"))
    .slice(0, NAME_CHARS)
    .join("")
    .replace(/^[._]+|[._]+$/g, "");
  return slug ? `model_${versionId}_p${part}_${slug}.${kind}` : `model_${versionId}_p${part}.${kind}`;
}

/** Share URL for a specific version of a project: the project is in the path
 * (`<base><id>`, deep-linkable) and the version is pinned with `?v=`. */
export function shareUrl(origin: string, base: string, projectId: number, versionId: number): string {
  const path = base.endsWith("/") ? `${base}${projectId}` : `${base}/${projectId}`;
  const url = new URL(path, origin);
  url.searchParams.set("v", String(versionId));
  return url.toString();
}

/** One distinct solid of a version kept in solids, and how many of its parts place it. */
export interface DistinctPart {
  solid: number;
  /** What the first part placing it is called. */
  name: string;
  count: number;
  /** What it is offered as: STEP only where its STEP is kept. */
  kinds: PartFileKind[];
}

/** What each distinct part is offered as, in display order. */
export const PART_FILE_KINDS: { kind: PartFileKind; label: string; desc: string }[] = [
  { kind: "step", label: "STEP", desc: "B-Rep — engineering / CAD interchange" },
  { kind: "stl", label: "STL", desc: "Mesh — 3D printing" },
  { kind: "3mf", label: "3MF", desc: "Mesh with each part named — 3D printing" },
];

/** The version's distinct parts, each once with its count, in the order the
 * parts first place them; null where it is not read as kept in solids -- a part
 * that says no solid, or places one whose mesh is not kept -- and it is offered
 * as its own part files as it always was.
 *
 * A kit placing one wheel four times then offers one wheel, "× 4", rather than
 * four saves of the same file: a solid's file is at its own origin, so the
 * four would be the same bytes. */
export function distinctParts(
  version: Pick<Version, "parts" | "kept_parts" | "artifacts" | "unverified">,
): DistinctPart[] | null {
  const placed = keptInSolids(version);
  if (placed === null) return null;
  const steps = new Set(
    version.artifacts.filter((a) => (a.kind as string) === "solid_step").map((a) => a.part),
  );
  const found = new Map<number, DistinctPart>();
  for (const part of placed) {
    const seen = found.get(part.solid);
    if (seen) seen.count += 1;
    else
      found.set(part.solid, {
        solid: part.solid,
        name: part.name,
        count: 1,
        kinds: partKinds(steps.has(part.solid)),
      });
  }
  return [...found.values()];
}

/** What the whole of a version kept in solids is offered as: STEP only where its
 * whole STEP is kept, the meshes always, written from its solids. */
export function wholeKinds(version: Pick<Version, "artifacts">): PartFileKind[] {
  return partKinds(version.artifacts.some((a) => (a.kind as string) === "assembly_step"));
}

function partKinds(step: boolean): PartFileKind[] {
  return PART_FILE_KINDS.map((k) => k.kind).filter((kind) => kind !== "step" || step);
}

/** What to save a distinct part's file as: its number and name, as a piece's. */
export function partFilename(versionId: number, part: DistinctPart, kind: PartFileKind): string {
  return downloadFilename(versionId, kind as ArtifactKind, part.solid, part.name).replace(
    `model_${versionId}_p`,
    `model_${versionId}_solid`,
  );
}
