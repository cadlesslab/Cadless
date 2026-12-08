/** Staged generation progress + error recovery. */
import type { ProgressEvent } from "../api";
import { Button } from "../components";
import { summarizeProgress } from "./progress";

const STATUS_ICON: Record<string, string> = {
  done: "✓",
  active: "•",
  error: "✕",
  pending: "·",
};

export interface ErrorRemedy {
  label: string;
  onSelect: () => void;
}

export function StagedProgress({
  events,
  onRetry,
  onEdit,
  remedy = null,
}: {
  events: ProgressEvent[];
  onRetry: () => void;
  onEdit: () => void;
  remedy?: ErrorRemedy | null;
}) {
  const { state, steps, attempt, errorText } = summarizeProgress(events);
  if (state === "idle") return null;
  // A run refused before any stage began has no progress to show, and a column
  // of pending steps under the refusal reads as a build that stalled.
  const showProgress = !(state === "error" && steps.every((s) => s.status === "pending"));

  return (
    <div className={`staged staged-${state}`} aria-live="polite">
      {showProgress && (
        <>
          <ol className="staged-steps">
            {steps.map((s) => (
              <li key={s.key} className={`staged-step step-${s.status}`}>
                <span className="staged-dot" aria-hidden>
                  {STATUS_ICON[s.status]}
                </span>
                <span className="staged-label">{s.label}</span>
              </li>
            ))}
          </ol>

          <div className="staged-meta">
            {state === "running" && <span className="staged-note">Generating…</span>}
            {state === "success" && <span className="staged-note ok">Done</span>}
            {attempt > 1 && <span className="staged-attempt">attempt {attempt}</span>}
          </div>
        </>
      )}

      {state === "error" && (
        <div className="staged-error" role="alert">
          <p className="staged-error-text">{errorText}</p>
          <div className="staged-actions">
            {/* The first button is the one to press: the remedy where there is
                one, since retrying before acting on it is refused again. */}
            {remedy && (
              <Button size="sm" variant="primary" onClick={remedy.onSelect}>
                {remedy.label}
              </Button>
            )}
            <Button size="sm" variant={remedy ? "default" : "primary"} onClick={onRetry}>
              Retry
            </Button>
            <Button size="sm" variant="ghost" onClick={onEdit}>
              Edit prompt
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
