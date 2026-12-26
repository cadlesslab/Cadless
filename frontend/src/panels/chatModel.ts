/** Derive a chat transcript from store state — a pure view over versions + the
 * live SSE event stream (no separate conversation persistence). Each version is
 * one turn: the user's prompt followed by the assistant's result. A generation
 * in flight appends a live turn, which is dropped once its version lands (the
 * `done` event's version_id appears in `versions`). Unit-tested. */
import type {
  AssemblyFindings,
  ChatEvent,
  ClarificationAnswer,
  ClarificationQuestion,
  ContentBlock,
  CritiqueView,
  MessageOut,
  ProgressEvent,
  Version,
} from "../api";

export type ChatMessage =
  | { kind: "user"; id: string; text: string }
  | { kind: "assistant"; id: string; version: Version }
  | { kind: "live"; id: "live"; events: ProgressEvent[] }
  // Block-based transcript: a markdown `text` turn, or an assistant
  // result that links a produced version (rendered with the result/action card).
  | { kind: "text"; id: string; role: string; text: string }
  // The model's reasoning, rendered as a collapsible "Thought" pane.
  | { kind: "thinking"; id: string; text: string }
  | { kind: "result"; id: string; versionId: number | null; ok: boolean; error: string | null }
  // A clarification turn: questions + optional quick-reply chips that
  // send a normal user message on click.
  | { kind: "clarification"; id: string; questions: ClarificationQuestion[]; turn?: TurnFlags }
  // An ordered plan, rendered as a numbered list ahead of the action card.
  | { kind: "plan"; id: string; steps: string[] }
  // How a multi-part build goes together, shown after the card that produced it.
  // `frames` counts the drawings stored against the version rather than naming
  // them: a URL kept in a transcript outlives the route that served it, so the
  // reader fetches each by index the way an attachment is fetched.
  | {
      kind: "guide";
      id: string;
      versionId: number | null;
      parts: string[];
      steps: string[];
      frames: number;
    }
  // A picture belonging to one turn — a reference the user attached, or a render
  // the critique reviewer was shown. It carries where to ask for the bytes rather
  // than the bytes: the transcript hands back an image block with its `data`
  // emptied, and `index` is which of this message's images to fetch. `role` is
  // what tells the two apart, since by then both are just image blocks.
  | {
      kind: "image";
      id: string;
      role: string;
      messageId: number;
      index: number;
      mediaType: string | null;
      reading: string | null;
    }
  // What the assembly check found wrong with one tool's build, read back from the
  // tool result the turn stored: the check's own words, apart from the reply.
  | ({ kind: "assembly-findings"; id: string } & BuildFindings)
  // The in-flight `POST /chat` turn, rendered incrementally from its SSE events.
  | { kind: "live-chat"; id: "live-chat"; turn: LiveTurn };

/** The per-turn options a turn was sent with. */
export type TurnFlags = { assembly: boolean; forge: boolean };

/** The assembly check's findings on one build, and whether that build was kept,
 * since findings arrive on builds of both kinds. */
export type BuildFindings = AssemblyFindings & { kept: boolean };

/** One round of the render critique: the renders the reviewer was shown, and the
 * verdict it wrote about them. `feedback` is empty when `matches` is true. */
export interface CritiqueRound {
  attempt: number;
  matches: boolean;
  feedback: string;
  views: CritiqueView[];
}

/** A live turn assembled from the `POST /chat` SSE event stream. */
export interface LiveTurn {
  /** Accumulated `text_delta`s as a single markdown string. */
  text: string;
  /** Accumulated `thinking_delta`s — the model's streamed reasoning. */
  thinking: string;
  /** Accumulated `codegen_delta`s — the build123d code streamed live as the
   * codegen model writes it during a fresh generate_model. */
  codegen: string;
  /** Stages lifted out of `tool_progress` events, fed to `StagedProgress`. */
  stageEvents: ProgressEvent[];
  /** The newest render-critique round, or null if the turn had none. */
  critique: CritiqueRound | null;
  /** The settled tool result, if one arrived. */
  result: { versionId: number | null; ok: boolean; error: string | null } | null;
  /** The assembly check's findings on each tool result that carried any. */
  findings: BuildFindings[];
  /** Clarification questions, if the turn ended asking for input. */
  clarification: ClarificationQuestion[] | null;
  /** The ordered plan steps, if the turn emitted a plan before acting. */
  plan: string[] | null;
  /** Queued/steer messages injected mid-run, in arrival order. */
  steers: string[];
  /** The turn's stop reason once it ends. */
  stopReason: string | null;
  /** An error detail when the turn faulted / was aborted. */
  error: string | null;
  /** The HTTP status of a turn refused before it streamed, or null. */
  errorStatus: number | null;
  /** True once the turn has ended (turn_end or error). */
  done: boolean;
}

/** Coerce a persisted clarification block's `input.questions` payload into typed
 * questions. Tolerant of the loose `Record<string, unknown>` shape. */
function questionsFromInput(input: Record<string, unknown> | null | undefined): ClarificationQuestion[] {
  const raw = input?.questions;
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((q): q is Record<string, unknown> => typeof q === "object" && q !== null)
    .map((q) => {
      const options = Array.isArray(q.options) ? q.options.map(String) : undefined;
      // Only where it is one of the options: a mark on nothing would mark none.
      const recommended =
        typeof q.recommended === "string" && options?.includes(q.recommended)
          ? q.recommended
          : undefined;
      return { text: String(q.text ?? ""), options, ...(recommended ? { recommended } : {}) };
    })
    .filter((q) => q.text);
}

/** The options of the turn that asked, as a stored clarification keeps them, or
 * undefined where it keeps none that can be read. */
function turnFromInput(input: Record<string, unknown> | null | undefined): TurnFlags | undefined {
  const turn = input?.turn as Record<string, unknown> | null | undefined;
  if (typeof turn?.assembly !== "boolean" || typeof turn.forge !== "boolean") return undefined;
  return { assembly: turn.assembly, forge: turn.forge };
}

/** The one message whose questions can be answered, with the options of the
 * turn that asked where the transcript keeps them: the last message that asks
 * any, whichever way its turn ended, unless the user has said something since.
 * `live` where it is the turn still on screen from its events and not yet the
 * transcript's. Answers are to the last questions asked and to no earlier ones;
 * a form whose turn failed is sent again by Retry, not answered afresh. */
export function answerable(
  messages: ChatMessage[],
): { id: string; questions: ClarificationQuestion[]; live: boolean; turn?: TurnFlags } | null {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m.kind === "clarification")
      return { id: m.id, questions: m.questions, live: false, turn: m.turn };
    if (m.kind === "live-chat" && m.turn.clarification && m.turn.clarification.length > 0)
      return { id: m.id, questions: m.turn.clarification, live: true };
    if (m.kind === "user" || ((m.kind === "text" || m.kind === "image") && m.role === "user"))
      return null;
  }
  return null;
}

/** The id of the one message whose questions can be answered, or null. */
export function answerableId(messages: ChatMessage[]): string | null {
  return answerable(messages)?.id ?? null;
}

/** What "Decide for me" answers each question with: the option the model
 * recommended, else the first it offered, else that the choice is the model's. */
export function decidedAnswers(questions: ClarificationQuestion[]): ClarificationAnswer[] {
  return questions.map((q) => ({
    question: q.text,
    answer:
      (q.recommended && q.options?.includes(q.recommended) ? q.recommended : q.options?.[0]) ??
      DECIDE_FOR_ME,
  }));
}

/** The answer to a question that offers no option to decide between. */
export const DECIDE_FOR_ME = "Decide for me";

/** A form's answers as the server files the turn's message: numbered as the
 * questions were, a question left unanswered keeping its number, then whatever
 * was typed beside them; one answer to the one question asked, with nothing
 * typed, is the bare reply. `answered` is each question's answer by its place,
 * `undefined` where it has none. */
export function answersText(answered: (string | undefined)[], note: string): string {
  const given = answered.flatMap((answer, i) => (answer ? [{ i, answer }] : []));
  if (given.length === 0) return note;
  if (answered.length === 1 && !note) return given[0].answer;
  const lines = given.map(({ i, answer }) => `${i + 1}. ${answer}`).join("\n");
  return note ? `${lines}\n\n${note}` : lines;
}

/** Coerce a persisted plan block's `input.steps` payload into a string list.
 * Tolerant of the loose `Record<string, unknown>` shape. */
function stepsFromInput(input: Record<string, unknown> | null | undefined): string[] {
  const raw = input?.steps;
  if (!Array.isArray(raw)) return [];
  return raw.map(String).filter((s) => s.trim());
}

/** Coerce a persisted guide block's `input` payload into named parts, ordered
 * steps, and how many drawings were stored beside them. Tolerant of the loose
 * `Record<string, unknown>` shape, like the plan coercer above. */
function guideFromInput(input: Record<string, unknown> | null | undefined) {
  const rawParts = input?.parts;
  const frames = input?.frames;
  return {
    parts: Array.isArray(rawParts) ? rawParts.map(String).filter((p) => p.trim()) : [],
    steps: stepsFromInput(input),
    frames: typeof frames === "number" && frames > 0 ? Math.floor(frames) : 0,
  };
}

/** The assembly check's findings in a verdict, or null where there are none.
 *
 * Tolerant of the loose shape it is read from — a stored tool result is JSON
 * written by whatever engine ran the turn — and keeps only lines that are words,
 * so an entry of the wrong type cannot reach the page as something else. */
function findingsFrom(verdict: unknown): AssemblyFindings | null {
  if (typeof verdict !== "object" || verdict === null) return null;
  const { failures, unchecked, notes } = verdict as Record<string, unknown>;
  const words = (raw: unknown) =>
    Array.isArray(raw) ? raw.filter((l): l is string => typeof l === "string" && l.trim() !== "") : [];
  const noted = words(notes);
  const found: AssemblyFindings = { failures: words(failures), unchecked: words(unchecked) };
  if (noted.length) found.notes = noted;
  return found.failures.length || found.unchecked.length || noted.length ? found : null;
}

// Parsed once per stored block: the transcript is rebuilt on every streamed
// event, and a tool result's content carries the whole script it built.
const findingsByBlock = new WeakMap<ContentBlock, BuildFindings | null>();

/** The findings a stored tool result carries in its verdict, or null.
 *
 * The block's content is the JSON the model was handed; the check's verdict sits
 * under `assembly`, and `ok` says whether the build was kept. Content that does
 * not parse as JSON yields nothing: an error message, or a result an older engine
 * stored with a note after the JSON. */
function storedFindings(block: ContentBlock): BuildFindings | null {
  const cached = findingsByBlock.get(block);
  if (cached !== undefined) return cached;
  let found: BuildFindings | null = null;
  try {
    const parsed: unknown = JSON.parse(block.content ?? "");
    if (typeof parsed === "object" && parsed !== null) {
      const summary = parsed as Record<string, unknown>;
      const words = findingsFrom(summary.assembly);
      if (words) found = { ...words, kept: summary.ok !== false };
    }
  } catch {
    found = null;
  }
  findingsByBlock.set(block, found);
  return found;
}

/** Map a block-based transcript (`GET /projects/{id}/messages`) to chat messages.
 * `text` blocks become markdown turns; an `image` block becomes a picture to
 * fetch; an assistant message that produced a version becomes a result card.
 * `tool_use`/`tool_result` blocks are internal and not surfaced, apart from the
 * assembly check's findings a tool result carries. */
export function messagesFromBlocks(messages: MessageOut[]): ChatMessage[] {
  const out: ChatMessage[] = [];
  for (const m of messages) {
    const id = `m${m.id}`;
    const images: ChatMessage[] = m.blocks
      .filter((b) => b.kind === "image")
      .map((b, index) => ({
        kind: "image",
        id: `${id}-i${index}`,
        role: m.role,
        messageId: m.id,
        index,
        mediaType: b.media_type ?? null,
        reading: b.reading ?? null,
      }));
    // This function orders a turn by kind rather than by block position, and the
    // two roles were written in opposite orders. A user's attachments lead their
    // words, because the turn was sent as pictures plus a caption. The assistant's
    // are renders of what the turn built, taken while it was still working, so
    // they follow its account of it and sit against the result card below.
    if (m.role === "user") out.push(...images);
    // Reasoning, if present, leads the turn (collapsible "Thought" pane).
    const thinking = m.blocks
      .filter((b) => b.kind === "thinking" && b.text)
      .map((b) => b.text)
      .join("\n\n")
      .trim();
    if (thinking) out.push({ kind: "thinking", id: `${id}-t`, text: thinking });
    const text = m.blocks
      .filter((b) => b.kind === "text" && b.text)
      .map((b) => b.text)
      .join("\n\n")
      .trim();
    if (text) out.push({ kind: "text", id, role: m.role, text });
    // An ordered plan leads the action card it precedes.
    const planBlock = m.blocks.find((b) => b.kind === "plan");
    if (planBlock) {
      const steps = stepsFromInput(planBlock.input);
      if (steps.length) out.push({ kind: "plan", id: `${id}-p`, steps });
    }
    if (m.role !== "user") out.push(...images);
    const clarBlock = m.blocks.find((b) => b.kind === "clarification");
    if (clarBlock) {
      const questions = questionsFromInput(clarBlock.input);
      const turn = turnFromInput(clarBlock.input);
      if (questions.length)
        out.push({
          kind: "clarification",
          id: text ? `${id}-c` : id,
          questions,
          ...(turn ? { turn } : {}),
        });
    }
    if (m.role === "assistant" && m.version_id != null) {
      out.push({
        // Keep React keys unique when a turn carries both a text block and a card.
        kind: "result",
        id: text ? `${id}-r` : id,
        versionId: m.version_id,
        ok: m.status !== "error",
        error: m.error,
      });
    }
    // After the card, which shows the build that was kept: each box is about one
    // of the turn's builds, in the order it made them, and says whether it was
    // the one kept.
    m.blocks
      .filter((b) => b.kind === "tool_result")
      .forEach((b, index) => {
        const found = storedFindings(b);
        if (found) out.push({ kind: "assembly-findings", id: `${id}-a${index}`, ...found });
      });
    // After the card, because it describes what the card produced. The turn's
    // last guide, since the card shows its last build and the drawings are read
    // off that build's version: where that build wrote none, an earlier one's
    // still shows, as when only the first was read.
    const guideBlock = m.blocks.filter((b) => b.kind === "guide").at(-1);
    if (guideBlock) {
      const guide = guideFromInput(guideBlock.input);
      if (guide.steps.length)
        out.push({ kind: "guide", id: `${id}-g`, versionId: m.version_id, ...guide });
    }
  }
  return out;
}

/** Build the full chat transcript: the persisted block-based messages plus the
 * in-flight `POST /chat` turn (optimistic user bubble + live assistant turn).
 * The live turn is shown while a chat turn is generating; once it settles the
 * reloaded `messages` carry it instead. */
export function chatTranscript(
  messages: MessageOut[],
  chatEvents: ChatEvent[],
  generating: boolean,
  pending: string | null,
): ChatMessage[] {
  const msgs = messagesFromBlocks(messages);
  if (generating || chatEvents.length > 0) {
    if (pending) msgs.push({ kind: "text", id: "live-user", role: "user", text: pending });
    const turn = liveTurnFromEvents(chatEvents);
    // Queued steer messages render as user bubbles in the transcript,
    // ahead of the live assistant turn that applies them at its next boundary.
    turn.steers.forEach((text, i) =>
      msgs.push({ kind: "text", id: `live-steer-${i}`, role: "user", text }),
    );
    msgs.push({ kind: "live-chat", id: "live-chat", turn });
  }
  return msgs;
}

/** Fold a `POST /chat` SSE event list into a `LiveTurn` view-model. */
export function liveTurnFromEvents(events: ChatEvent[]): LiveTurn {
  let text = "";
  let thinking = "";
  let codegen = "";
  const stageEvents: ProgressEvent[] = [];
  let critique: CritiqueRound | null = null;
  let result: LiveTurn["result"] = null;
  const findings: BuildFindings[] = [];
  let clarification: ClarificationQuestion[] | null = null;
  let plan: string[] | null = null;
  const steers: string[] = [];
  let stopReason: string | null = null;
  let error: string | null = null;
  let errorStatus: number | null = null;
  let done = false;

  for (const e of events) {
    switch (e.event) {
      case "text_delta":
        text += e.text;
        break;
      case "thinking_delta":
        thinking += e.text;
        break;
      case "codegen_delta":
        codegen += e.text;
        break;
      case "tool_progress":
        stageEvents.push(e.stage);
        break;
      case "critique":
        // Each round replaces the last rather than stacking. Only the round a
        // turn ended on is persisted, so a live turn that kept them all would
        // shed everything but the final one the moment the transcript reloaded.
        critique = { attempt: e.attempt, matches: e.matches, feedback: e.feedback, views: e.views };
        break;
      case "tool_result": {
        result = { versionId: e.version_id, ok: e.ok, error: e.error };
        const found = findingsFrom(e.assembly_findings);
        if (found) findings.push({ ...found, kept: e.ok });
        break;
      }
      case "clarification":
        clarification = e.questions;
        break;
      case "plan":
        plan = e.steps;
        break;
      case "steer":
        steers.push(e.text);
        break;
      case "turn_end":
        stopReason = e.stop_reason;
        done = true;
        break;
      case "error":
        // `error` doubles as the turn's failed flag, so an empty detail must not
        // leave it empty.
        error = e.detail || "The turn failed, and no reason was given.";
        errorStatus = e.status ?? null;
        done = true;
        break;
    }
  }
  return {
    text, thinking, codegen, plan, steers, stageEvents, critique, result, findings, clarification,
    stopReason, error, errorStatus, done,
  };
}

export function toMessages(
  versions: Version[],
  events: ProgressEvent[],
  generating: boolean,
  pendingText = "",
): ChatMessage[] {
  const msgs: ChatMessage[] = [];
  for (const v of versions) {
    msgs.push({ kind: "user", id: `u${v.id}`, text: v.prompt });
    msgs.push({ kind: "assistant", id: `a${v.id}`, version: v });
  }

  const start = events.find((e) => e.event === "start");
  const done = events.find((e) => e.event === "done");
  const settledId = done && done.event === "done" ? done.version_id : null;
  const settled = settledId != null && versions.some((v) => v.id === settledId);
  const showLive = (generating || events.length > 0) && !settled;

  if (showLive) {
    const text = (start && start.event === "start" ? start.intent : "") || pendingText;
    if (text) msgs.push({ kind: "user", id: "live-user", text });
    msgs.push({ kind: "live", id: "live", events });
  }

  return msgs;
}
