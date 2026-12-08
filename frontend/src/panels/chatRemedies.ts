/** What a build offers beside a chat turn its server refused: one button that
 * opens a registered panel.
 *
 * Keyed by HTTP status, because the status is the one thing about a refusal the
 * engine and a build see the same way. The build's server chooses it and writes
 * the sentence; the chat shows the sentence and, where a remedy is registered
 * for that status, a way to act on it.
 *
 * A remedy names a panel rather than carrying a callback. What pressing it does
 * stays the engine's — open a flyout the rail already knows how to open — so a
 * button in the chat can do nothing the rail could not already do, and a remedy
 * whose panel was never registered draws no button rather than one that opens
 * an empty flyout.
 *
 * Registering replaces rather than refuses, and returns a withdrawal that a
 * later registration under the same status outlives.
 */
import { panelFor, type PanelId } from "./registry";

export interface ChatRemedy {
  /** The button's text, and so its accessible name. */
  label: string;
  /** The panel the button opens: an id registered with `registerPanel`. */
  panel: PanelId;
}

const REGISTERED = new Map<number, ChatRemedy>();

/** Offer `remedy` beside a chat turn refused with `status`, replacing one
 * already registered for it.
 *
 * Register at module load, the way the panel seam does: a refused turn reads
 * this registry when it renders and subscribes to nothing. */
export function registerChatRemedy(status: number, remedy: ChatRemedy): () => void {
  // A copy, so each registration is its own entry: a handle withdraws only the
  // registration that returned it, even when a caller registers one object twice.
  const entry: ChatRemedy = { label: remedy.label, panel: remedy.panel };
  REGISTERED.set(status, entry);
  return () => {
    if (REGISTERED.get(status) === entry) REGISTERED.delete(status);
  };
}

/** Withdraw the remedy for `status`. The pair to `registerChatRemedy`. */
export function unregisterChatRemedy(status: number): void {
  REGISTERED.delete(status);
}

/** The remedy for a turn refused with `status`, or nothing — nothing as well
 * when the panel it names is not registered in this build. */
export function remedyFor(status: number | null): ChatRemedy | undefined {
  if (status == null) return undefined;
  const remedy = REGISTERED.get(status);
  return remedy && panelFor(remedy.panel) ? remedy : undefined;
}
