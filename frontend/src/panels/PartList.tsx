/** The parts of the version open, by name and colour, each one hideable.
 *
 * Pointing at a part, or moving focus onto it, picks it out in the viewport.
 * Where the file drawn groups its parts, they are listed as it groups them, and
 * a group's row hides, shows and picks out every part below it. The choices
 * live in the viewport's store, keyed by part ordinal, because the viewport is
 * what acts on them; this only reads and sets them. */
import { useEffect, useRef } from "react";

import { type Version, wholeAssemblyUrl } from "../api";
import { Button } from "../components";
import type { PartTreeNode, PublishedPartTree } from "../viewport/partTree";
import { useViewport, viewportStore } from "../viewport/viewportStore";
import { type PartRow, partRows } from "./partRows";

/** The rows of `tree` where it was read from this version's whole-assembly file
 * and lists exactly the parts `rows` does, else null: the file of the version
 * before can still be mounted while this one's loads, and its tree is not this
 * version's however its parts are numbered. */
function treeFor(tree: PublishedPartTree | null, version: Version, rows: PartRow[]): PartTreeNode[] | null {
  if (!tree || tree.url !== wholeAssemblyUrl(version.id, "assembly_glb")) return null;
  const listed = tree.nodes.flatMap((node) => node.parts).sort((a, b) => a - b);
  const parts = rows.map((row) => row.part).sort((a, b) => a - b);
  const same = listed.length === parts.length && listed.every((part, i) => part === parts[i]);
  return same ? tree.nodes : null;
}

function Swatch({ color }: { color: string | null }) {
  return (
    <span
      className={color ? "part-swatch" : "part-swatch none"}
      style={color ? { background: color } : undefined}
      title={color ? undefined : "No colour set"}
      data-testid="part-swatch"
    />
  );
}

/** One row of the list — a part, parts drawn from one solid, or a group — and,
 * for a group, the rows inside it. */
function TreeRow({
  node,
  rows,
  hidden,
  previewing,
  selected,
}: {
  node: PartTreeNode;
  rows: PartRow[];
  hidden: readonly number[];
  previewing: boolean;
  selected: number | null;
}) {
  const group = node.children.length > 0;
  const shown = node.parts.filter((part) => !hidden.includes(part));
  const first = rows.find((row) => row.part === node.parts[0]);
  const name = group
    ? node.name || "group"
    : node.parts.length > 1
      ? `${node.name || first?.name} × ${node.parts.length}`
      : (first?.name ?? node.name);
  const pick = (parts: readonly number[]) => viewportStore.highlightParts(previewing ? [] : parts);
  const isSelected = !group && selected !== null && node.parts.includes(selected);
  return (
    <li>
      <label
        className={isSelected ? "part-row selected" : "part-row"}
        onMouseEnter={() => pick(node.parts)}
        onMouseLeave={() => pick([])}
      >
        <input
          type="checkbox"
          checked={shown.length === node.parts.length}
          ref={(box) => {
            if (box) box.indeterminate = shown.length > 0 && shown.length < node.parts.length;
          }}
          disabled={previewing}
          onChange={() => viewportStore.setPartsHidden(node.parts, shown.length === node.parts.length)}
          onFocus={() => pick(node.parts)}
          onBlur={() => pick([])}
        />
        {group ? null : <Swatch color={first?.color ?? null} />}
        <span className={group ? "part-name part-group-name" : "part-name"}>{name}</span>
      </label>
      {group && (
        <ul>
          {node.children.map((child, i) => (
            <TreeRow
              key={`${child.parts[0]}-${i}`}
              node={child}
              rows={rows}
              hidden={hidden}
              previewing={previewing}
              selected={selected}
            />
          ))}
        </ul>
      )}
    </li>
  );
}

export function PartList({ version }: { version: Version }) {
  const rows = partRows(version);
  const hidden = useViewport((s) => s.hiddenParts);
  const tree = useViewport((s) => s.partTree);
  const selected = useViewport((s) => s.selectedPart);
  const list = useRef<HTMLElement>(null);
  // A part picked in the viewport may sit far down a long list.
  useEffect(() => {
    if (selected === null) return;
    list.current?.querySelector(".part-row.selected")?.scrollIntoView?.({ block: "nearest" });
  }, [selected]);
  // While something else is in the viewport — a catalogue's mesh, or its note
  // that it has none — these parts are not drawn, and a toggle that changes
  // nothing anyone can see reads as a broken one.
  const previewing = useViewport((s) => s.preview !== null);

  // A part left hidden or picked out when the list goes away would stay that
  // way with nothing on screen to say why, or to undo it.
  useEffect(
    () => () => {
      viewportStore.highlightPart(null);
      viewportStore.showAllParts();
    },
    [],
  );

  if (rows.length === 0) return null;
  const grouped = treeFor(tree, version, rows);
  const nodes = grouped ?? rows.map((row) => ({ name: row.name, parts: [row.part], children: [] }));

  return (
    <section className="part-list" aria-label="Parts" ref={list}>
      <div className="part-list-head">
        <span className="part-list-title">Parts · {rows.length}</span>
        {hidden.length > 0 && (
          <Button
            size="sm"
            variant="ghost"
            disabled={previewing}
            onClick={() => viewportStore.showAllParts()}
          >
            Show all
          </Button>
        )}
      </div>
      <ul className={grouped ? "part-tree" : undefined}>
        {nodes.map((node, i) => (
          <TreeRow
            key={`${node.parts[0]}-${i}`}
            node={node}
            rows={rows}
            hidden={hidden}
            previewing={previewing}
            selected={selected}
          />
        ))}
      </ul>
    </section>
  );
}
