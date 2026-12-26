/** Renders one chat turn: a user bubble, an assistant result card, or the live
 * in-flight assistant turn (streaming staged progress). Reuses the version
 * thumbnail cache and the version actions from the History panel. */
import { useEffect, useRef, useState } from "react";

import { attachmentUrl, guideFrameUrl } from "../api";
import type { ClarificationAnswer, ClarificationQuestion, Version } from "../api";
import { Button, IconButton, CadlessIcon, TextInput } from "../components";
import { measureText } from "../measures";
import { useStoreSelector } from "../state";
import type { useApp } from "../useApp";
import { AssemblyCheck } from "./AssemblyCheck";
import { answersText, decidedAnswers } from "./chatModel";
import type { CritiqueRound, LiveTurn, ChatMessage as Msg } from "./chatModel";
import { remedyFor } from "./chatRemedies";
import { Markdown } from "./markdown";
import { openPanel } from "./openPanel";
import { StagedProgress } from "./StagedProgress";
import { useThumbnail } from "./thumbnails";

type App = ReturnType<typeof useApp>;

function Thumb({ id, ok }: { id: number; ok: boolean }) {
  const src = useThumbnail(id);
  return (
    <span className="ver-thumb">
      {src ? (
        <img src={src} alt="" />
      ) : (
        <span className={`ver-thumb-ph ${ok ? "" : "bad"}`}>{ok ? "◳" : "⚠"}</span>
      )}
    </span>
  );
}

function metricsLine(v: Version): string {
  const { unit, size, volume } = measureText(v.volume, v.bbox);
  const parts: string[] = [];
  if (volume) parts.push(volume);
  if (size) parts.push(`${size} ${unit}`);
  return parts.join(" · ");
}

function AssistantResult({ v, app }: { v: Version; app: App }) {
  // Catalog items are read-only: re-running would overwrite baked artifacts at
  // the wrong scale (#31), and the backend refuses it with a 403.
  const isCatalog = useStoreSelector(
    (s) => s.projects.find((p) => p.id === v.project_id)?.is_catalog ?? false,
  );
  return (
    <div className={`result-card ${v.ok ? "" : "bad"}`}>
      <button
        className="result-main"
        onClick={() => app.showVersion(v.id)}
        title={`Show v${v.id} in viewport`}
      >
        <Thumb id={v.id} ok={v.ok} />
        <span className="result-meta">
          <span className="result-top">
            <span className={v.ok ? "ok" : "bad"}>v{v.id}</span>
            {v.parent_version_id != null && (
              <span className="ver-lineage" title={`refined from v${v.parent_version_id}`}>
                ↳ v{v.parent_version_id}
              </span>
            )}
          </span>
          {v.ok ? (
            <span className="result-metrics">{metricsLine(v)}</span>
          ) : (
            <span className="result-error">{v.error ?? "Generation failed."}</span>
          )}
        </span>
      </button>

      {/* No code here: the chat keeps to the conversation, and the code is
          reachable outside it. */}
      <div className="result-actions">
        <IconButton label={`Use v${v.id} prompt`} onClick={() => app.recallPrompt(v.prompt)}>
          ↩
        </IconButton>
        {!isCatalog && (
          <IconButton label={`Re-run v${v.id}`} onClick={() => void app.rerunVersion(v.id)}>
            ↻
          </IconButton>
        )}
      </div>
    </div>
  );
}

/** Result card for a block-based assistant turn, resolving the version by id. */
function ResultByVersion({
  versionId,
  ok,
  error,
  app,
}: {
  versionId: number | null;
  ok: boolean;
  error: string | null;
  app: App;
}) {
  const version = useStoreSelector((s) => s.versions.find((v) => v.id === versionId) ?? null);
  if (version) return <AssistantResult v={version} app={app} />;
  // Version not loaded into the store (e.g. transcript ahead of versions).
  return (
    <div className={`result-card ${ok ? "" : "bad"}`}>
      <span className="result-meta">
        {ok ? (
          <span className="ok">v{versionId}</span>
        ) : (
          <span className="result-error">{error ?? "Generation failed."}</span>
        )}
      </span>
    </div>
  );
}

/** The model's reasoning as a collapsible "Thought for Ns" pane.
 *
 * While a turn is `streaming` the pane is open so the reasoning streams in live;
 * once the turn completes (or for a persisted, already-finished turn) it is
 * collapsed by default — the user can re-expand it to inspect the reasoning. The
 * elapsed time is measured while streaming and frozen on completion. */
function ThinkingPane({ text, streaming = false }: { text: string; streaming?: boolean }) {
  const [open, setOpen] = useState(streaming);
  const [seconds, setSeconds] = useState(0);
  const startRef = useRef<number | null>(null);

  // Collapse automatically once streaming ends (turn completed).
  const wasStreaming = useRef(streaming);
  useEffect(() => {
    if (wasStreaming.current && !streaming) setOpen(false);
    wasStreaming.current = streaming;
  }, [streaming]);

  // Tick the elapsed-seconds counter while the reasoning is streaming.
  useEffect(() => {
    if (!streaming) return;
    if (startRef.current === null) startRef.current = Date.now();
    const id = setInterval(() => {
      setSeconds(Math.floor((Date.now() - (startRef.current ?? Date.now())) / 1000));
    }, 250);
    return () => clearInterval(id);
  }, [streaming]);

  const label = streaming
    ? `Thinking${seconds > 0 ? ` for ${seconds}s` : "…"}`
    : seconds > 0
      ? `Thought for ${seconds}s`
      : "Thought";

  return (
    <div className={`thinking-pane ${open ? "open" : ""}`}>
      <button
        type="button"
        className="thinking-toggle"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="thinking-caret" aria-hidden>
          {open ? "▾" : "▸"}
        </span>
        {label}
      </button>
      {open && <div className="thinking-body">{text}</div>}
    </div>
  );
}

/** What the newest block of `# comment` lines in streamed code says, or null
 * before the model has written one. A block is read from its first line with any
 * words in it: a comment wrapped over several lines would otherwise show its tail,
 * often mid-sentence, and a `# ----------` rule above a heading would show as
 * dashes. Decoration (ASCII or box-drawing rules, a leading bullet) and closing
 * punctuation are trimmed, since the status line's dots already end the phrase.
 * The line still being streamed is left out, so the status does not spell out
 * half-written words. */
function latestComment(code: string): string | null {
  const finished = code.split("\n").slice(0, -1);
  let latest: string | null = null;
  let inBlock = false;
  let taken = false;
  for (const line of finished) {
    const comment = /^[ \t]*#(?:[ \t]+(.*))?$/.exec(line);
    if (!comment) {
      inBlock = false;
      continue;
    }
    if (!inBlock) [inBlock, taken] = [true, false];
    const words = (comment[1] ?? "").replace(
      /^[-=*#~_\u2022\u2500-\u257F\s]+|[-=*#~_\u2500-\u257F\s.,;:…]+$/g,
      "",
    );
    if (!taken && words) [latest, taken] = [words, true];
  }
  return latest;
}

/** Stands in for the build123d code the codegen model streams, which the chat
 * deliberately does not show: in the conversation it would be noise, and the code
 * stays reachable outside the chat. While live it is one line saying what is being
 * built in the model's own words — its newest code comment, or "Writing code"
 * until it writes one — rather than phrases kept here, which would be a list to
 * maintain and would say nothing about this part. Once the turn settles it is a
 * fixed line count with no way to open the code from here. Only comment lines and
 * the line count are read from `code`; no statement of the code reaches the DOM.
 *
 * The changing phrase is `aria-hidden` inside the live region, so a screen reader
 * hears "Writing code" at most once rather than an announcement per comment, and
 * the same element carries "Wrote N lines" once the turn settles. */
function CodegenStatus({ code, streaming }: { code: string; streaming: boolean }) {
  if (!streaming) {
    const lines = code ? code.split("\n").length : 0;
    return (
      <p className="chat-thinking codegen-status" role="status">
        Wrote {lines} line{lines === 1 ? "" : "s"}
      </p>
    );
  }
  return (
    <p className="chat-thinking codegen-status" role="status">
      <span className="visually-hidden">Writing code</span>
      <span className="codegen-phrase" aria-hidden>
        {latestComment(code) ?? "Writing code"}
      </span>
      <span className="chat-thinking-dots" aria-hidden />
    </p>
  );
}

/** How a clarification is answered: the answers, each beside its question,
 * whatever was typed beside them, and the two as the turn's own bubble reads. */
export type OnAnswer = (answers: ClarificationAnswer[], note: string, shown: string) => void;

/** A clarification turn as one form: each question with its options as a group,
 * the option the model recommends marked, a line for anything else, and one
 * submit that hands every answer to `onAnswer` together -- the answers go out
 * as one turn, where an option that sent itself ended the clarification with
 * the other questions unanswered. "Decide for me" answers every question with
 * its recommended option. A clarification of one question is still answered by
 * a tap on an option, there being nothing else to wait for. With no `onAnswer`
 * the form is shown disabled. */
function Clarification({
  questions,
  onAnswer,
}: {
  questions: ClarificationQuestion[];
  onAnswer: OnAnswer | null;
}) {
  // Each question's answer by its place: the option picked, or what was typed
  // for a question that offers none.
  const [answered, setAnswered] = useState<Record<number, string>>({});
  const [note, setNote] = useState("");
  const disabled = onAnswer == null;
  const one = questions.length === 1;
  const byPlace = questions.map((_, i) => answered[i]?.trim() || undefined);
  const said = note.trim();
  const send = (given: (string | undefined)[], beside: string) => {
    const answers = questions.flatMap((q, i) =>
      given[i] ? [{ question: q.text, answer: given[i] as string }] : [],
    );
    onAnswer?.(answers, beside, answersText(given, beside));
  };
  const pick = (i: number, option: string) => {
    if (one) return send([option], said);
    // A second tap on the option picked takes the pick back.
    setAnswered((now) => ({ ...now, [i]: now[i] === option ? "" : option }));
  };
  return (
    <form
      className="clarification"
      onSubmit={(e) => {
        e.preventDefault();
        if (byPlace.some(Boolean) || said) send(byPlace, said);
      }}
    >
      {questions.map((q, i) => {
        const options = q.options ?? [];
        return (
          <fieldset className="clarify-q" key={i} disabled={disabled}>
            <legend className="clarify-text">{q.text}</legend>
            {options.length > 0 ? (
              <div className="clarify-chips">
                {options.map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    className="clarify-chip"
                    aria-pressed={one ? undefined : answered[i] === opt}
                    onClick={() => pick(i, opt)}
                  >
                    {opt}
                    {q.recommended === opt && (
                      <span className="clarify-recommended"> recommended</span>
                    )}
                  </button>
                ))}
              </div>
            ) : (
              <TextInput
                className="clarify-input"
                aria-label={q.text}
                placeholder="Your answer"
                value={answered[i] ?? ""}
                onChange={(e) => setAnswered((now) => ({ ...now, [i]: e.target.value }))}
              />
            )}
          </fieldset>
        );
      })}
      <TextInput
        className="clarify-input"
        aria-label="Anything else"
        placeholder="Anything else (optional)"
        value={note}
        disabled={disabled}
        onChange={(e) => setNote(e.target.value)}
      />
      <div className="clarify-actions">
        <Button
          type="submit"
          variant="primary"
          size="sm"
          disabled={disabled || !(byPlace.some(Boolean) || said)}
        >
          {one ? "Send answer" : "Send answers"}
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          disabled={disabled}
          onClick={() => {
            const decided = decidedAnswers(questions);
            onAnswer?.(
              decided,
              "",
              answersText(
                decided.map((d) => d.answer),
                "",
              ),
            );
          }}
        >
          Decide for me
        </Button>
      </div>
    </form>
  );
}

/** A picture belonging to a turn, as it comes back on a reload — a reference the
 * user attached, or a render the critique reviewer was shown.
 *
 * The `src` is a fetch rather than an inlined payload: the transcript hands back
 * an image block with its `data` emptied, so the only place the bytes exist is
 * behind the attachment route — and a session with four pictures in it would
 * otherwise re-download all of them inside every transcript response. */
function Attachment({
  messageId,
  index,
  mediaType,
  reading,
  fallbackAlt,
}: {
  messageId: number;
  index: number;
  mediaType: string | null;
  reading: string | null;
  /** What to say about the picture when no reading was written. The caller
   * supplies it because only the caller knows whose picture this is. */
  fallbackAlt: string;
}) {
  const projectId = useStoreSelector((s) => s.activeProjectId);
  if (projectId == null) return null;
  return (
    <img
      className="msg-image"
      src={attachmentUrl(projectId, messageId, index)}
      /* The reading is a model's written account of the picture, which makes it
         the only alt text anybody actually wrote. Without one the media type is
         all the transcript still knows, and saying which kind of file was handed
         over beats an empty alt on an image that carries the whole request. */
      alt={reading ?? `${fallbackAlt}${mediaType ? ` (${mediaType})` : ""}`}
      title={reading ?? undefined}
    />
  );
}

/** One round of the render critique: the views the reviewer was shown, and the
 * verdict it wrote about them.
 *
 * The bytes are inlined here rather than fetched the way {@link Attachment} does
 * it, because a round streams in while the turn that produced it is still
 * running — there is no persisted message yet to ask the attachment route for,
 * and showing the work as it happens is the whole reason this arrives live.
 *
 * The verdict is a sentence, and its colour repeats what the sentence already
 * says: a reader who cannot tell the two colours apart still gets the verdict. */
function RenderCritique({ round }: { round: CritiqueRound }) {
  const verdict = round.matches
    ? "The render matches the request."
    : round.feedback || "The reviewer asked for another attempt.";
  return (
    <figure className="critique">
      <div className="critique-views">
        {round.views.map((v) => (
          <img
            key={v.name}
            className="critique-view"
            src={`data:image/png;base64,${v.png_b64}`}
            alt={`The part as built, seen from the ${v.name}`}
          />
        ))}
      </div>
      <figcaption className="critique-verdict">
        {`Review of attempt ${round.attempt}: `}
        <span className={round.matches ? "ok" : "bad"}>{verdict}</span>
      </figcaption>
    </figure>
  );
}

/** An ordered plan: the steps the assistant intends to take for a
 * non-trivial part, rendered as a numbered list ahead of the action card. */
function PlanList({ steps }: { steps: string[] }) {
  return (
    <ol className="plan-list">
      {steps.map((step, i) => (
        <li key={i} className="plan-step">
          {step}
        </li>
      ))}
    </ol>
  );
}

/** How a multi-part build goes together: the parts, the steps, and the drawings.
 *
 * The steps are an ordered list for the same reason the plan's are — an assembly
 * order is one. Drawings are fetched by index against the version rather than
 * from a URL held in the transcript, which would outlive the route that served
 * it. A guide with none is ordinary: a build whose release headings were never
 * measured still has an order worth reading. */
function AssemblyGuide({
  versionId,
  parts,
  steps,
  frames,
}: {
  versionId: number | null;
  parts: string[];
  steps: string[];
  frames: number;
}) {
  return (
    <div className="assembly-guide">
      {parts.length > 0 && <p className="assembly-guide-parts">Parts: {parts.join(", ")}</p>}
      <PlanList steps={steps} />
      {versionId != null && frames > 0 && (
        <div className="assembly-guide-frames">
          {Array.from({ length: frames }, (_, frame) => (
            <img
              key={frame}
              src={guideFrameUrl(versionId, frame)}
              alt={
                frames === 1
                  ? "The parts of this model, shown pulled apart"
                  : `Assembly step ${frame + 1} of ${frames}`
              }
              loading="lazy"
            />
          ))}
        </div>
      )}
    </div>
  );
}

/** The in-flight `POST /chat` turn: streamed markdown + nested StagedProgress +
 * the settled result card, plus a stopped/error note. */
function LiveChat({
  turn,
  app,
  onRetry,
  onEdit,
  onAnswer,
}: {
  turn: LiveTurn;
  app: App;
  onRetry: () => void;
  onEdit: () => void;
  onAnswer: OnAnswer | null;
}) {
  // Surface a turn-level error (abort / provider failure) through the reused
  // StagedProgress error UI, so it settles to a stopped state with Retry/Edit.
  const stageEvents = turn.error
    ? [...turn.stageEvents, { event: "error", detail: turn.error } as const]
    : turn.stageEvents;
  // Read on every render rather than held: a build registers its remedies at
  // module load, before any turn is refused.
  const remedy = turn.error ? remedyFor(turn.errorStatus) : undefined;
  const streaming = !turn.done;
  // While the turn streams: one that has ended is no longer stopping, though the
  // read that brought its end may still be open.
  const stopping = useStoreSelector((s) => s.stopping) && streaming;
  // Nothing surfaced yet but the turn is live → show a "thinking" placeholder so
  // the panel never looks frozen while the model reasons before its first token.
  // A critique round counts as content here even though the stages it belongs to
  // do not: stage events are collected and delivered in one burst once the tool
  // settles, so a turn deep in the repair loop has captures on screen and an
  // empty `stageEvents` — and would otherwise claim to be waiting on its first
  // token while showing the reviewer's renders.
  const idle =
    streaming &&
    !turn.text &&
    !turn.thinking &&
    !turn.codegen &&
    !turn.critique &&
    turn.stageEvents.length === 0 &&
    !(turn.plan && turn.plan.length > 0) &&
    !(turn.clarification && turn.clarification.length > 0);
  return (
    <>
      {turn.thinking && <ThinkingPane text={turn.thinking} streaming={!turn.done} />}
      {turn.codegen && <CodegenStatus code={turn.codegen} streaming={!turn.done} />}
      {turn.text && (
        <div className="live-text">
          <Markdown text={turn.text} />
          {streaming && <span className="stream-cursor" aria-hidden />}
        </div>
      )}
      {idle && !stopping && (
        <p className="chat-thinking" role="status">
          Thinking<span className="chat-thinking-dots" aria-hidden />
        </p>
      )}
      {turn.plan && turn.plan.length > 0 && <PlanList steps={turn.plan} />}
      {stageEvents.length > 0 && (
        <StagedProgress
          events={stageEvents}
          onRetry={onRetry}
          onEdit={onEdit}
          remedy={remedy && { label: remedy.label, onSelect: () => openPanel(remedy.panel) }}
        />
      )}
      {turn.critique && <RenderCritique round={turn.critique} />}
      {turn.result && turn.result.versionId != null && (
        <ResultByVersion
          versionId={turn.result.versionId}
          ok={turn.result.ok}
          error={turn.result.error}
          app={app}
        />
      )}
      {turn.findings.map((found, i) => (
        <AssemblyCheck key={i} {...found} />
      ))}
      {turn.clarification && turn.clarification.length > 0 && (
        <Clarification questions={turn.clarification} onAnswer={onAnswer} />
      )}
      {/* Last, below whatever the turn is still doing, and in place of the
          Thinking placeholder rather than beside it: both would describe the
          same wait, and differently. */}
      {stopping && (
        <p className="chat-thinking" role="status">
          Stopping after the current step…
        </p>
      )}
    </>
  );
}

export function ChatMessage({
  msg,
  app,
  onRetry,
  onEdit,
  onAnswer,
}: {
  msg: Msg;
  app: App;
  onRetry: () => void;
  onEdit: () => void;
  onAnswer: OnAnswer | null;
}) {
  // A picture takes its side of the thread from its role, ahead of the
  // fallthrough below — which takes any unbranched kind to be an assistant result
  // and reads `version` off it. Which side is not decoration: an attachment shown
  // under the assistant avatar reads as something the model produced rather than
  // something it was handed, and a render the model made, shown in the user's
  // bubble, reads as a reference the user supplied.
  if (msg.kind === "image") {
    if (msg.role === "user") {
      return (
        <div className="msg msg-user">
          <div className="msg-bubble msg-bubble-image">
            <Attachment
              messageId={msg.messageId}
              index={msg.index}
              mediaType={msg.mediaType}
              reading={msg.reading}
              fallbackAlt="Attached image"
            />
          </div>
        </div>
      );
    }
    // No avatar: a settled round comes back as one of these per view, and a
    // repeated avatar beside each reads as several things the model said. The
    // thread gathers a run of them into one grid, so they arrive as a block.
    return (
      <div className="msg msg-assistant msg-capture">
        <div className="msg-body">
          <Attachment
            messageId={msg.messageId}
            index={msg.index}
            mediaType={msg.mediaType}
            reading={msg.reading}
            fallbackAlt="A render of the part this turn built"
          />
        </div>
      </div>
    );
  }

  if (msg.kind === "user" || (msg.kind === "text" && msg.role === "user")) {
    return (
      <div className="msg msg-user">
        <div className="msg-bubble">{msg.text}</div>
      </div>
    );
  }

  return (
    <div className="msg msg-assistant">
      <span className="msg-avatar" aria-hidden>
        <CadlessIcon size={16} />
      </span>
      <div className="msg-body">
        {msg.kind === "live" ? (
          <StagedProgress events={msg.events} onRetry={onRetry} onEdit={onEdit} />
        ) : msg.kind === "live-chat" ? (
          <LiveChat turn={msg.turn} app={app} onRetry={onRetry} onEdit={onEdit} onAnswer={onAnswer} />
        ) : msg.kind === "thinking" ? (
          <ThinkingPane text={msg.text} />
        ) : msg.kind === "text" ? (
          <Markdown text={msg.text} />
        ) : msg.kind === "clarification" ? (
          <Clarification questions={msg.questions} onAnswer={onAnswer} />
        ) : msg.kind === "plan" ? (
          <PlanList steps={msg.steps} />
        ) : msg.kind === "guide" ? (
          <AssemblyGuide
            versionId={msg.versionId}
            parts={msg.parts}
            steps={msg.steps}
            frames={msg.frames}
          />
        ) : msg.kind === "assembly-findings" ? (
          <AssemblyCheck
            failures={msg.failures}
            unchecked={msg.unchecked}
            notes={msg.notes}
            kept={msg.kept}
          />
        ) : msg.kind === "result" ? (
          <ResultByVersion
            versionId={msg.versionId}
            ok={msg.ok}
            error={msg.error}
            app={app}
          />
        ) : (
          <AssistantResult v={msg.version} app={app} />
        )}
      </div>
    </div>
  );
}
