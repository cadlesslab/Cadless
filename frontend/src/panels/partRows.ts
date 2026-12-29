/** What the part list shows for each part of a version. Pure / unit-tested. */
import * as THREE from "three";

import { listedParts, type Version } from "../api";
import { keptInSolids } from "../viewport/placement";
import { partsOf } from "./exportFormats";

export interface PartRow {
  /** The ordinal the part's files are fetched by, and the viewport moves it by. */
  part: number;
  /** What the reader is shown: the name its build gave it, or its number. */
  name: string;
  /** The swatch colour as CSS, or null where the build gave the part none. */
  color: string | null;
  /** Of a version kept in solids: the solid the part places, which every part
   * placing it shares, and what the part is called with no number beside its
   * name, which is what a row of several parts of one solid reads. */
  solid?: number;
  plain?: string;
}

/** The name a version's build gave part `part`, on one line, or null where it
 * gave none.
 *
 * `part<i>` is what the engine calls a part its build did not name, so it is
 * no name: read as one, a list would call the part by its zero-based number
 * where everything else counts from one. */
export function givenName(version: Version, part: number): string | null {
  return nameOf(listedParts(version).find((p) => p.index === part)?.name, part);
}

function nameOf(given: string | undefined, part: number): string | null {
  const name = (given ?? "").split(/\s+/).filter(Boolean).join(" ");
  return name && name !== `part${part}` ? name : null;
}

/** What each of the parts `ordinals` names is called, in the same order.
 *
 * A part is called by its build's name, or `part N` counted from one where it
 * has none. Where two parts would read alike — two that share a name, or a name
 * that is another part's number — each named one has its number beside its
 * name, so two parts that share a name, or a name and a number, are told
 * apart. */
export function partLabels(version: Version, ordinals: readonly number[]): string[] {
  return labelsOf(
    ordinals.map((part) => givenName(version, part)),
    ordinals,
  );
}

function labelsOf(given: (string | null)[], ordinals: readonly number[]): string[] {
  const plain = ordinals.map((part, i) => given[i] ?? `part ${part + 1}`);
  const seen = new Map<string, number>();
  for (const label of plain) seen.set(label, (seen.get(label) ?? 0) + 1);
  return plain.map((label, i) =>
    seen.get(label)! > 1 && given[i] !== null ? `${label} (part ${ordinals[i] + 1})` : label,
  );
}

/** One row per part of a version drawn in parts, in part order; none for a
 * version with one part.
 *
 * The parts are those it holds a GLB for, or, where it is kept in solids and
 * so holds none, those it says place a solid. */
export function partRows(version: Version): PartRow[] {
  const kept = keptInSolids(version);
  const ordinals = kept ? kept.map((p) => p.index) : partsOf(version, "glb").map((a) => a.part);
  if (ordinals.length < 2) return [];
  // Read once: looked for part by part, a kit's hundreds would each be sought
  // among the hundreds.
  const listed = new Map(listedParts(version).map((p) => [p.index, p]));
  const given = ordinals.map((part) => nameOf(listed.get(part)?.name, part));
  const labels = labelsOf(given, ordinals);
  return ordinals.map((part, i) => {
    const color = listed.get(part)?.color ?? null;
    const row: PartRow = { part, name: labels[i], color: color ? swatch(color) : null };
    const solid = kept ? listed.get(part)?.solid : undefined;
    return solid === undefined ? row : { ...row, solid, plain: given[i] ?? `part ${part + 1}` };
  });
}

/** The rows as a list shows them where nothing groups them: a version kept in
 * solids has every part placing one solid folded into one row, in the order the
 * solids are first placed, so a kit placing a screw two hundred times lists the
 * screw once with its count. Any other version's rows stand as they are. */
export function rowGroups(rows: PartRow[]): { name: string; parts: number[] }[] {
  const groups: { name: string; plain: string; parts: number[] }[] = [];
  const bySolid = new Map<number, (typeof groups)[number]>();
  for (const row of rows) {
    const same = row.solid === undefined ? undefined : bySolid.get(row.solid);
    if (same) {
      // Several parts of one solid are one thing, counted: the number that told
      // the first from its namesakes would name one of them.
      if (same.parts.length === 1) same.name = same.plain;
      same.parts.push(row.part);
      continue;
    }
    const group = { name: row.name, plain: row.plain ?? row.name, parts: [row.part] };
    if (row.solid !== undefined) bySolid.set(row.solid, group);
    groups.push(group);
  }
  return groups.map(({ name, parts }) => ({ name, parts }));
}

/** The colour the build gave a part, as the viewport draws a coloured part, or
 * null for one that is not four numbers.
 *
 * The colour is held as linear values and the viewport shows them converted to
 * sRGB, so the swatch is converted the same way: a mid grey written as 0.5 would
 * otherwise read darker in the list than on the model. Checked rather than
 * trusted, because the result is written into a CSS value, where anything but a
 * number would be read as CSS. */
function swatch(color: readonly unknown[]): string | null {
  if (color.length !== 4 || !color.every((v) => typeof v === "number" && Number.isFinite(v))) {
    return null;
  }
  const [r, g, b, a] = color as number[];
  const c = new THREE.Color()
    .setRGB(r, g, b, THREE.LinearSRGBColorSpace)
    .getRGB({ r: 0, g: 0, b: 0 }, THREE.SRGBColorSpace);
  const alpha = Math.min(Math.max(a, 0), 1);
  return `rgba(${Math.round(c.r * 255)}, ${Math.round(c.g * 255)}, ${Math.round(c.b * 255)}, ${alpha})`;
}
