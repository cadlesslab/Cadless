/** The mark over a model drawn from files this engine did not rebuild.
 *
 * What is on screen could not be shown to be this engine's own, so it is said
 * where it is looked at, not only in the panel that refuses to print it. Not
 * shown while a viewport preview is up: what is drawn then is not this version. */
import type { Version } from "../api";

export function UnverifiedBanner({ version, previewing }: { version: Version | null; previewing: boolean }) {
  if (!version?.unverified || previewing) return null;
  return (
    <div className="vp-preview vp-unverified" role="status" data-testid="unverified-banner">
      <span className="vp-preview-what">Unverified preview</span>
      <span className="vp-preview-where">Not rebuilt by this engine</span>
    </div>
  );
}
