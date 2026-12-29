/** Generated-code panel: syntax highlight, copy, collapse, error line. */
import { Fragment, useMemo, useState } from "react";

import { IconButton, Tooltip, useToast } from "../components";
import { extractErrorLine, highlightPython } from "./codeHighlight";

const COLLAPSE_THRESHOLD = 12; // lines shown when collapsed

/** The most lines drawn from the top. A kit's script can hold tens of thousands,
 * and a row is highlighted and laid out for each one drawn; copying takes them all. */
export const MOST_ROWS = 2000;

/** The most characters drawn from the top, whatever the rows: highlighting
 * costs by the character, and two thousand long rows are megabytes of markup. */
export const MOST_DRAWN_CHARS = 200_000;

/** The longest line highlighted and drawn whole; a longer one is drawn cut, as text. */
export const MOST_LINE_CHARS = 2000;

/** How many lines are drawn either side of an error past what the top shows. */
export const AROUND_ERROR = 20;

/** How many of `lines` the top shows: at most `most`, and at most MOST_DRAWN_CHARS. */
function topOf(lines: string[], most: number): number {
  let drawn = 0;
  let count = 0;
  while (count < lines.length && count < most) {
    drawn += Math.min(lines[count].length, MOST_LINE_CHARS);
    if (count > 0 && drawn > MOST_DRAWN_CHARS) break;
    count += 1;
  }
  return count;
}

const escaped = (text: string) =>
  text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** One line as markup: highlighted, or cut and left as text where it is too long. */
function drawn(line: string): string {
  if (line.length <= MOST_LINE_CHARS) return highlightPython(line);
  const more = line.length - MOST_LINE_CHARS;
  return `${escaped(line.slice(0, MOST_LINE_CHARS))} … (${more} more characters)`;
}

export function CodePanel({
  code,
  error,
  fromTree,
}: {
  code: string;
  error?: string | null;
  /** The version was changed part by part and no one script could be written
   * to hold the change: `code` is the version's before it. */
  fromTree?: boolean;
}) {
  const toast = useToast();
  const [collapsed, setCollapsed] = useState(false);
  const lines = useMemo(() => code.replace(/\n$/, "").split("\n"), [code]);
  const errorLine = extractErrorLine(error);
  const collapsible = lines.length > COLLAPSE_THRESHOLD;
  const most = collapsed && collapsible ? COLLAPSE_THRESHOLD : MOST_ROWS;
  // Only the lines drawn are highlighted, so a long script costs what is shown of it.
  const top = useMemo(() => topOf(lines, most), [lines, most]);
  // An error past what the top shows is drawn with the lines around it: in a
  // kit's script the recipes start thousands of lines down, and that is where
  // a build fails.
  const errorAt = errorLine !== null && errorLine > top && errorLine <= lines.length ? errorLine : null;
  const from = errorAt === null ? lines.length : Math.max(top, errorAt - 1 - AROUND_ERROR);
  const to = errorAt === null ? lines.length : Math.min(lines.length, errorAt + AROUND_ERROR);
  const rows = useMemo(
    () => [
      ...lines.slice(0, top).map((line, i) => ({ lineNo: i + 1, html: drawn(line) })),
      ...lines.slice(from, to).map((line, i) => ({ lineNo: from + i + 1, html: drawn(line) })),
    ],
    [lines, top, from, to],
  );
  const between = errorAt === null ? 0 : from - top;
  const after = lines.length - (errorAt === null ? top : to);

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
      {fromTree && (
        // The code below builds something else than what is shown: said here,
        // where it is read and copied from.
        <p className="hint codepanel-kept" role="note">
          This script does not hold the latest change. The model was changed part by part, and the
          change could not be written as one script, so the code below is from before it.
        </p>
      )}
      <pre className="code-rows" aria-label="Generated code">
        {rows.map(({ lineNo, html }) => (
          <Fragment key={lineNo}>
            {between > 0 && lineNo === from + 1 && (
              <div className="code-line code-more">… {between} lines not shown</div>
            )}
            <div className={`code-line ${errorLine === lineNo ? "code-line-error" : ""}`}>
              <span className="code-gutter">{lineNo}</span>
              <code className="code-content" dangerouslySetInnerHTML={{ __html: html || " " }} />
            </div>
          </Fragment>
        ))}
        {after > 0 && (
          <div className="code-line code-more">
            … {after} more lines{collapsed ? "" : " (Copy code takes the whole script)"}
          </div>
        )}
      </pre>
    </div>
  );
}
