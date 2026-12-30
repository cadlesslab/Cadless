/** Which rows of a long list are in the page at once.
 *
 * A kit places hundreds of parts, and a list that renders a row for each is
 * rendered again whole whenever one of them is pointed at. Past
 * `WINDOW_FROM` rows a list is scrolled in a box of its own and holds only the
 * rows in view and a few either side, with the room the rest would take left
 * empty above and below; a shorter list is rendered whole, as it always was. */
import { useCallback, useState, type CSSProperties, type UIEvent } from "react";

/** A list of more rows than this is windowed. */
export const WINDOW_FROM = 100;

/** How many rows a windowed list holds at once: a box's worth and the rows
 * kept ready either side of it. */
export const WINDOW_ROWS = 60;

/** How many of those rows are kept above the first one in view. */
const ROWS_AHEAD = 15;

export interface RowWindow {
  /** Whether the list is windowed at all. */
  windowed: boolean;
  /** The rows held: `start` up to, not including, `end`. */
  start: number;
  end: number;
  /** The room, in pixels, of the rows left out above and below. */
  before: number;
  after: number;
}

/** The rows of a list of `count`, each `rowPx` tall, held while it is scrolled
 * `top` pixels down. */
export function rowWindow(count: number, top: number, rowPx: number): RowWindow {
  if (count <= WINDOW_FROM) return { windowed: false, start: 0, end: count, before: 0, after: 0 };
  const first = Math.max(0, Math.floor(top / rowPx) - ROWS_AHEAD);
  const start = Math.min(first, count - WINDOW_ROWS);
  const end = start + WINDOW_ROWS;
  return { windowed: true, start, end, before: start * rowPx, after: (count - end) * rowPx };
}

/** The style that makes each row of a windowed list `rowPx` tall: the one
 * place the height is said, read by the stylesheet as `--row-px`, so the room
 * counted for the rows left out and the rows drawn cannot disagree. */
export const rowHeight = (rowPx: number) => ({ "--row-px": `${rowPx}px` }) as CSSProperties;

/** The window of a list of `count` rows as it is scrolled: what to render, the
 * handler its scrolling box takes, and `reveal`, which brings a row into the
 * window and returns how far down the box must be scrolled to show it. */
export function useRowWindow(count: number, rowPx: number) {
  const [top, setTop] = useState(0);
  const onScroll = useCallback(
    (event: UIEvent<HTMLElement>) => setTop(event.currentTarget.scrollTop),
    [],
  );
  const reveal = useCallback(
    (row: number) => {
      const to = row * rowPx;
      setTop(to);
      return to;
    },
    [rowPx],
  );
  // A list that shrank under a box scrolled far down starts again from its top.
  const held = rowWindow(count, Math.min(top, Math.max(0, count * rowPx)), rowPx);
  return { ...held, onScroll, reveal };
}
