/** Open a rail panel from somewhere other than the rail.
 *
 * Which panel is open is the app shell's own state, and it stays there: this is
 * a way to ask the shell, not a second copy of the answer. A copy here would be
 * one the rail's own clicks never updated. With no shell listening, asking opens
 * nothing.
 */
import type { PanelId } from "./registry";

type Listener = (id: PanelId) => void;

const LISTENERS = new Set<Listener>();

/** Ask whoever draws the rail to open the panel registered under `id`. */
export function openPanel(id: PanelId): void {
  for (const listener of LISTENERS) listener(id);
}

/** Hear every `openPanel` call until the returned function is called. */
export function onOpenPanel(listener: Listener): () => void {
  LISTENERS.add(listener);
  return () => {
    LISTENERS.delete(listener);
  };
}
