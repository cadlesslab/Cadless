/** Generated-code panel: syntax highlight, copy, collapse, error line. */
import { useMemo, useState } from "react";

import { IconButton, Tooltip, useToast } from "../components";
import { extractErrorLine, highlightPython } from "./codeHighlight";

const COLLAPSE_THRESHOLD = 12; // lines shown when collapsed

/** The most lines drawn at once. A kit's script can hold tens of thousands, and
 * a row is highlighted and laid out for each one drawn; copying takes them all. */
export const MOST_ROWS = 2000;

export function CodePanel({ code, error }: { code: string; error?: string | null }) {
  const toast = useToast();
  const [collapsed, setCollapsed] = useState(false);
  const lines = useMemo(() => code.replace(/\n$/, "").split("\n"), [code]);
  const errorLine = extractErrorLine(error);
  const collapsible = lines.length > COLLAPSE_THRESHOLD;
  const most = collapsed && collapsible ? COLLAPSE_THRESHOLD : MOST_ROWS;
  // Only the lines drawn are highlighted, so a long script costs what is shown of it.
  const shown = useMemo(() => lines.slice(0, most).map(highlightPython), [lines, most]);
  const hidden = lines.length - shown.length;

  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      toast.success("Code copied");
    } catch {
      toast.error("Copy failed");
    }
  }

  return (
    <div className="codepanel">
      <div className="codepanel-head">
        <span className="codepanel-title">build123d</span>
        <span className="codepanel-actions">
          {collapsible && (
            <button className="vp-chip" onClick={() => setCollapsed((c) => !c)}>
              {collapsed ? "Expand" : "Collapse"}
            </button>
          )}
          <Tooltip label="Copy code">
            <IconButton label="Copy code" onClick={copy}>⧉</IconButton>
          </Tooltip>
        </span>
      </div>
      <pre className="code-rows" aria-label="Generated code">
        {shown.map((html, i) => {
          const lineNo = i + 1;
          const isError = errorLine === lineNo;
          return (
            <div key={i} className={`code-line ${isError ? "code-line-error" : ""}`}>
              <span className="code-gutter">{lineNo}</span>
              <code className="code-content" dangerouslySetInnerHTML={{ __html: html || " " }} />
            </div>
          );
        })}
        {hidden > 0 && (
          <div className="code-line code-more">
            … {hidden} more lines{collapsed ? "" : " (Copy code takes the whole script)"}
          </div>
        )}
      </pre>
    </div>
  );
}
