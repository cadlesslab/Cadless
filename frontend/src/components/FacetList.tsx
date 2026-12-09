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
      {/* `role="list"` restated because Safari drops the role from a list
          whose bullets are styled away, and the list's name goes with it. */}
      <ul role="list" aria-labelledby={id}>
        {shown.map((f) => (
          <li key={f.key}>
            <button
              className="facet-row"
              // Named outright, the same as a counted chip, so the count is
              // read as a count rather than run into the label.
              aria-label={f.count === undefined ? undefined : `${f.label} (${f.count})`}
              // How a panel finds this row again to put focus back on it
              // after stepping out of the facet it opened.
              data-facet-key={f.key}
              onClick={() => onPick(f.key)}
            >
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
