/** One item on one line: a small picture, the title, a meta line, and the
 * actions it carries.
 *
 * A grid of cards splits a narrow panel into columns too narrow for a title,
 * so a long catalog reads as a wall of half-titles; a row gives the title the
 * panel's whole width and spends less of the screen on each item. It is in the
 * kit for the same reason the card is: every panel that browses should draw
 * the same list, because two lists in one app that stop looking alike are the
 * first thing a person notices.
 */
import { type ReactNode, useId } from "react";

import { ItemThumb } from "./ItemCard";

export function ItemRow({
  title,
  meta,
  marks,
  thumbnailUrl,
  fallbackIcon,
  onOpen,
  actions,
  selected,
  disabled,
}: {
  title: string;
  meta: ReactNode;
  /** What the row says that is worth noticing — that an item is unverified,
   * that it is here already — with its own separator, said after the meta line.
   * The line is one line, and where it runs out the meta line is cut short to
   * keep these whole: at its end they would be the first thing an ellipsis
   * took. */
  marks?: ReactNode;
  /** Already absolute, or already prefixed with `API_BASE` — this component
   * does not know which server the picture came from. */
  thumbnailUrl?: string | null;
  /** Shown where there is no picture, and where one failed to arrive. */
  fallbackIcon: ReactNode;
  onOpen: () => void;
  /** Shown on hover or focus, outside the open button: a control inside it
   * would be a button in a button, and a click on it would open the row too. */
  actions?: ReactNode;
  /** The row whose item is open right now. */
  selected?: boolean;
  /** Whether opening this row is refused for now — opening is itself a
   * request, so a list that holds its actions while one is out holds this too. */
  disabled?: boolean;
}) {
  // The title is the button's whole name, so the meta line — where an item came
  // from, whether it is verified — is attached as its description to be heard.
  const metaId = useId();
  return (
    <div className={`item-row${selected ? " on" : ""}`}>
      <button
        className="item-row-open"
        aria-label={title}
        aria-describedby={metaId}
        aria-current={selected ? "true" : undefined}
        onClick={onOpen}
        disabled={disabled}
      >
        <ItemThumb thumbnailUrl={thumbnailUrl} fallbackIcon={fallbackIcon} />
        <span className="item-row-text">
          <span className="item-row-name">{title}</span>
          <span className="item-row-meta" id={metaId}>
            <span className="item-row-facts">{meta}</span>
            {marks && <span className="item-row-marks">{marks}</span>}
          </span>
        </span>
      </button>
      {actions && <span className="item-row-actions">{actions}</span>}
    </div>
  );
}
