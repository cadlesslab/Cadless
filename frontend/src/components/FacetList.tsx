/** A list of facets to step into, one per row, each with how many it holds.
 *
 * Chips wrap, so as a catalog grows its chips grow with it and push the list
 * they narrow off the first screen; a vertical list stays one row per facet and
 * reads as a table of contents. It is where browsing starts — pick a domain,
 * then narrow inside it with chips — rather than a filter laid over a list.
 */
import { type ReactNode, useId } from "react";

import type { Facet } from "./ItemCard";
import { ChevronDownIcon } from "./icons";

export function FacetList({
  facets,
  label,
  icon,
  onPick,
}: {
  facets: Facet[];
  /** Shown above the rows, and the list's accessible name. */
  label: string;
  /** What to draw at the start of a facet's row — a domain's icon, say. */
  icon?: (facet: Facet) => ReactNode;
  onPick: (key: string) => void;
}) {
  // A facet counted at zero leads to an empty list: a dead end a person would
  // have to walk into to discover, when the count already says so.
  const shown = facets.filter((f) => f.count !== 0);
  const id = useId();
  return (
    <section className="facet-list">
      <h3 className="browse-heading" id={id}>
        {label}
      </h3>
      <ul aria-labelledby={id}>
        {shown.map((f) => (
          <li key={f.key}>
            <button className="facet-row" onClick={() => onPick(f.key)}>
              {icon && (
                <span className="facet-icon" aria-hidden>
                  {icon(f)}
                </span>
              )}
              <span className="facet-name">{f.label}</span>
              {f.count !== undefined && <span className="facet-count">{f.count}</span>}
              <span className="facet-chevron" aria-hidden>
                <ChevronDownIcon size={12} />
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
