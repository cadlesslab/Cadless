import { describe, expect, it } from "vitest";

import type { ChatEvent, MessageOut, ProgressEvent, Version } from "../api";
import {
  answerableId,
  answersText,
  decidedAnswers,
  liveTurnFromEvents,
  messagesFromBlocks,
  toMessages,
} from "./chatModel";

function version(over: Partial<Version> = {}): Version {
  return {
    id: 1,
    project_id: 1,
    prompt: "a cube",
    code: "result=...",
    ok: true,
    error: null,
    volume: 8,
    bbox: [2, 2, 2],
    created_at: "",
    parameters: {},
    parent_version_id: null,
    plan_step: null,
    artifacts: [],
    ...over,
  };
}

describe("toMessages", () => {
  it("expands each version into a user + assistant turn", () => {
    const msgs = toMessages([version({ id: 1 }), version({ id: 2, prompt: "taller" })], [], false);
    expect(msgs.map((m) => m.kind)).toEqual(["user", "assistant", "user", "assistant"]);
    expect(msgs[0]).toMatchObject({ kind: "user", text: "a cube" });
    expect(msgs[3]).toMatchObject({ kind: "assistant", id: "a2" });
  });

  it("appends a live turn while generating, using the start event's intent", () => {
    const events: ProgressEvent[] = [
      { event: "start", intent: "a bracket", max_tries: 3 },
      { event: "stage", phase: "build", status: "begin", attempt: 1 },
    ];
    const msgs = toMessages([], events, true);
    expect(msgs.map((m) => m.kind)).toEqual(["user", "live"]);
    expect(msgs[0]).toMatchObject({ kind: "user", text: "a bracket" });
  });

  it("falls back to pendingText before the start event arrives", () => {
    const msgs = toMessages([], [], true, "optimistic prompt");
    expect(msgs[0]).toMatchObject({ kind: "user", text: "optimistic prompt" });
    expect(msgs[1].kind).toBe("live");
  });

  it("suppresses the live turn once its version has landed", () => {
    const events: ProgressEvent[] = [
      { event: "start", intent: "a cube", max_tries: 3 },
      { event: "done", version_id: 1, ok: true, attempt_count: 1 },
    ];
    const msgs = toMessages([version({ id: 1 })], events, false);
    // only the settled version's turn — no duplicate live turn
    expect(msgs.map((m) => m.kind)).toEqual(["user", "assistant"]);
  });

  it("keeps an error turn (no version created) visible", () => {
    const events: ProgressEvent[] = [
      { event: "start", intent: "a cube", max_tries: 3 },
      { event: "error", detail: "boom" },
    ];
    const msgs = toMessages([], events, false);
    expect(msgs.at(-1)?.kind).toBe("live");
  });
});

function msg(over: Partial<MessageOut> = {}): MessageOut {
  return {
    id: 1,
    seq: 1,
    role: "user",
    content: null,
    status: "ok",
    error: null,
    version_id: null,
    created_at: "",
    blocks: [],
    ...over,
  };
}

// What the assembly check found on a refused build.
const FAILURE = "part 1 and part 2 share 40 mm^3 of interior volume; they must not overlap";
const UNCHECKED =
  "assembly order: part 2 and part 3 touch where the check cannot follow their surfaces exactly";
// The note an interrupted turn ends on.
const INTERRUPTED = "This turn was interrupted before it finished, because the server stopped.";

function toolCall(id: string, content: unknown): MessageOut["blocks"] {
  return [
    { kind: "tool_use", id, name: "generate_model", input: {} },
    {
      kind: "tool_result",
      tool_use_id: id,
      content: typeof content === "string" ? content : JSON.stringify(content),
      is_error: true,
    },
  ];
}

function storedResult(content: unknown): MessageOut {
  return msg({
    id: 21,
    role: "assistant",
    status: "error",
    version_id: null,
    blocks: [...toolCall("t1", content), { kind: "text", text: "The parts did not fit." }],
  });
}

function refused(failure: string) {
  return { ok: false, assembly: { ok: false, failures: [failure], unchecked: [] } };
}

describe("messagesFromBlocks", () => {
  it("maps a user text block to a user message", () => {
    const msgs = messagesFromBlocks([
      msg({ id: 1, role: "user", blocks: [{ kind: "text", text: "make a **cube**" }] }),
    ]);
    expect(msgs).toEqual([{ kind: "text", id: "m1", role: "user", text: "make a **cube**" }]);
  });

  it("maps an assistant text block to an assistant markdown message", () => {
    const msgs = messagesFromBlocks([
      msg({ id: 2, role: "assistant", blocks: [{ kind: "text", text: "Here you go." }] }),
    ]);
    expect(msgs).toEqual([
      { kind: "text", id: "m2", role: "assistant", text: "Here you go." },
    ]);
  });

  it("maps an assistant message carrying a version_id to a result card", () => {
    const msgs = messagesFromBlocks([
      msg({ id: 3, role: "assistant", version_id: 9, blocks: [] }),
    ]);
    expect(msgs).toEqual([{ kind: "result", id: "m3", versionId: 9, ok: true, error: null }]);
  });

  it("flags a failed assistant turn on the result card", () => {
    const msgs = messagesFromBlocks([
      msg({ id: 4, role: "assistant", status: "error", error: "boom", version_id: 5, blocks: [] }),
    ]);
    expect(msgs[0]).toMatchObject({ kind: "result", versionId: 5, ok: false, error: "boom" });
  });

  // Neither ending is the turn failing: one is its user's choice, the other the
  // server's going away.
  it.each([
    ["stopped", null, "\n\nStopped. Kept the last build."],
    ["interrupted", INTERRUPTED, INTERRUPTED],
  ])("keeps the closing line of a turn settled as %s, and its model on an ok card", (status, error, closing) => {
    const msgs = messagesFromBlocks([
      msg({
        id: 5, role: "assistant", status, error, version_id: 8,
        blocks: [{ kind: "text", text: "Building the bracket." }, { kind: "text", text: closing }],
      }),
    ]);
    expect(msgs).toEqual([
      expect.objectContaining({ kind: "text", text: expect.stringContaining(closing.trim()) }),
      expect.objectContaining({ kind: "result", versionId: 8, ok: true }),
    ]);
  });

  it("maps a clarification block to a clarification message with questions + chips", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 6,
        role: "assistant",
        blocks: [
          {
            kind: "clarification",
            input: {
              questions: [
                { text: "Metric or imperial?", options: ["mm", "in"] },
                { text: "Through-hole or blind?" },
              ],
            },
          },
        ],
      }),
    ]);
    expect(msgs).toEqual([
      {
        kind: "clarification",
        id: "m6",
        questions: [
          { text: "Metric or imperial?", options: ["mm", "in"] },
          { text: "Through-hole or blind?", options: undefined },
        ],
      },
    ]);
  });

  it("keeps a question's recommended option only where it is one of its options", () => {
    const [asked] = messagesFromBlocks([
      msg({
        id: 6,
        role: "assistant",
        blocks: [
          {
            kind: "clarification",
            input: {
              questions: [
                { text: "A?", options: ["x", "y"], recommended: "y" },
                { text: "B?", options: ["x", "y"], recommended: "z" },
                { text: "C?", recommended: "x" },
              ],
              turn: { assembly: true, forge: false },
            },
          },
        ],
      }),
    ]);
    expect(asked).toEqual({
      kind: "clarification",
      id: "m6",
      // The options of the turn that asked, for the toggles an answer goes out with.
      turn: { assembly: true, forge: false },
      questions: [
        { text: "A?", options: ["x", "y"], recommended: "y" },
        { text: "B?", options: ["x", "y"] },
        { text: "C?", options: undefined },
      ],
    });
  });

  it("shows a turn filed from a form's answers as its words, with no questions of its own", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 7,
        role: "user",
        blocks: [
          { kind: "clarification", input: { answers: [{ question: "A?", answer: "x" }] } },
          { kind: "text", text: "x" },
        ],
      }),
    ]);
    expect(msgs).toEqual([{ kind: "text", id: "m7", role: "user", text: "x" }]);
  });

  it("reads the asking turn's options only where both are a yes or a no", () => {
    const stored = (turn: unknown) =>
      messagesFromBlocks([
        msg({ id: 6, role: "assistant", blocks: [{ kind: "clarification", input: { questions: [{ text: "A?" }], turn } }] }),
      ])[0];
    expect(stored({ assembly: false, forge: true })).toMatchObject({ turn: { assembly: false, forge: true } });
    expect(stored({ assembly: "yes", forge: true })).not.toHaveProperty("turn");
    expect(stored(undefined)).not.toHaveProperty("turn");
  });

  it("lets only the last questions asked be answered, and none once the user has spoken", () => {
    const asks = (id: string) => ({ kind: "clarification" as const, id, questions: [{ text: "A?" }] });
    const says = (id: string) => ({ kind: "text" as const, id, role: "user", text: "ok" });
    const reply = { kind: "text" as const, id: "m9", role: "assistant", text: "Done." };
    expect(answerableId([asks("m2"), says("m3"), asks("m4")])).toBe("m4");
    expect(answerableId([asks("m2"), says("m3")])).toBeNull();
    // A turn that failed after them leaves them the last thing asked.
    const failed = liveTurnFromEvents([{ event: "error", detail: "boom" }]);
    expect(answerableId([asks("m2"), { kind: "live-chat", id: "live-chat", turn: failed }])).toBe("m2");
    const asking = liveTurnFromEvents([{ event: "clarification", questions: [{ text: "B?" }] }]);
    expect(answerableId([asks("m2"), { kind: "live-chat", id: "live-chat", turn: asking }])).toBe("live-chat");
    expect(answerableId([reply])).toBeNull();
  });

  it("writes a form's answers as the server files them", () => {
    expect(answersText(["mm", undefined, "a bracket"], "")).toBe("1. mm\n3. a bracket");
    expect(answersText(["mm", "blind"], "stainless")).toBe("1. mm\n2. blind\n\nstainless");
    // One answer to the one question asked is the bare reply.
    expect(answersText(["PETG"], "")).toBe("PETG");
    expect(answersText(["PETG"], "thin walls")).toBe("1. PETG\n\nthin walls");
    expect(answersText([undefined, undefined], "just build it")).toBe("just build it");
  });

  it("decides each question by its recommended option, then its first, then the model", () => {
    expect(
      decidedAnswers([
        { text: "A?", options: ["x", "y"], recommended: "y" },
        { text: "B?", options: ["x", "y"] },
        { text: "C?" },
      ]),
    ).toEqual([
      { question: "A?", answer: "y" },
      { question: "B?", answer: "x" },
      { question: "C?", answer: "Decide for me" },
    ]);
  });

  it("maps a plan block to an ordered plan message ahead of the result card", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 9,
        role: "assistant",
        version_id: 42,
        blocks: [
          { kind: "plan", input: { steps: ["base plate", "bolt circle", "fillets"] } },
        ],
      }),
    ]);
    expect(msgs).toEqual([
      { kind: "plan", id: "m9-p", steps: ["base plate", "bolt circle", "fillets"] },
      { kind: "result", id: "m9", versionId: 42, ok: true, error: null },
    ]);
  });

  it("maps a guide block to an assembly guide after the result card", () => {
    // After, because it describes what the card produced. The plan above leads
    // the card for the opposite reason: it is what the card was told to do.
    const msgs = messagesFromBlocks([
      msg({
        id: 9,
        role: "assistant",
        version_id: 42,
        blocks: [
          {
            kind: "guide",
            input: {
              parts: ["base", "arm"],
              steps: ["Start with base.", "Fit arm to base."],
              frames: 2,
            },
          },
        ],
      }),
    ]);
    expect(msgs).toEqual([
      { kind: "result", id: "m9", versionId: 42, ok: true, error: null },
      {
        kind: "guide",
        id: "m9-g",
        versionId: 42,
        parts: ["base", "arm"],
        steps: ["Start with base.", "Fit arm to base."],
        frames: 2,
      },
    ]);
  });

  it("shows the guide of the turn's last build when the turn built twice", () => {
    // A generated model and then an edit of its numbers both describe their
    // parts; the card, and the drawings read off its version, are the edit's.
    const msgs = messagesFromBlocks([
      msg({
        id: 9,
        role: "assistant",
        version_id: 43,
        blocks: [
          { kind: "guide", input: { parts: ["base"], steps: ["Start with the first build."], frames: 1 } },
          { kind: "guide", input: { parts: ["base"], steps: ["Start with the edit."], frames: 1 } },
        ],
      }),
    ]);
    expect(msgs.filter((m) => m.kind === "guide")).toEqual([
      expect.objectContaining({ versionId: 43, steps: ["Start with the edit."] }),
    ]);
  });

  it("keeps a guide whose drawings were never made", () => {
    // A build whose release headings went unmeasured still has an order worth
    // reading, so the steps must not depend on there being pictures.
    const msgs = messagesFromBlocks([
      msg({
        id: 3,
        role: "assistant",
        version_id: null,
        blocks: [{ kind: "guide", input: { parts: [], steps: ["Start with part 1."] } }],
      }),
    ]);
    expect(msgs).toEqual([
      { kind: "guide", id: "m3-g", versionId: null, parts: [], steps: ["Start with part 1."], frames: 0 },
    ]);
  });

  it("drops a guide block carrying no steps", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 4,
        role: "assistant",
        version_id: null,
        blocks: [{ kind: "guide", input: { parts: ["base"], steps: [] } }],
      }),
    ]);
    expect(msgs).toEqual([]);
  });

  it("shows the assembly check's findings from a stored tool result, after the reply", () => {
    const msgs = messagesFromBlocks([
      storedResult({ ok: false, assembly: { ok: false, failures: [FAILURE], unchecked: [UNCHECKED] } }),
    ]);
    expect(msgs.map((m) => m.kind)).toEqual(["text", "assembly-findings"]);
    expect(msgs[1]).toEqual({
      kind: "assembly-findings",
      id: "m21-a0",
      failures: [FAILURE],
      unchecked: [UNCHECKED],
      kept: false,
    });
  });

  it("shows nothing for a stored result the check accepted", () => {
    const msgs = messagesFromBlocks([
      storedResult({ ok: true, assembly: { ok: true, failures: [], unchecked: [] } }),
    ]);
    expect(msgs.map((m) => m.kind)).toEqual(["text"]);
  });

  it.each([
    ["not JSON", "not json"],
    ["no verdict", { ok: false }],
    ["findings that are not a list", { ok: false, assembly: { failures: "one" } }],
    ["JSON null", null],
  ])("shows nothing for a stored result with %s", (_, content) => {
    expect(messagesFromBlocks([storedResult(content)]).map((m) => m.kind)).toEqual(["text"]);
  });

  it("shows a stored result's findings on a build that was kept, saying so", () => {
    // A build nobody asked to be an assembly is handed over with its verdict on
    // it, and the reader is the one left to act on what the check found.
    const msgs = messagesFromBlocks([
      storedResult({ ok: true, assembly: { ok: false, failures: [FAILURE], unchecked: [] } }),
    ]);
    expect(msgs.map((m) => m.kind)).toEqual(["text", "assembly-findings"]);
    expect(msgs[1]).toMatchObject({ failures: [FAILURE], kept: true });
  });

  it("shows what the check only noted on a build it accepted", () => {
    const note = "top touches no other part: it comes no closer than 1 mm to any of them";
    const msgs = messagesFromBlocks([
      storedResult({ ok: true, assembly: { ok: true, failures: [], unchecked: [], notes: [note, 4] } }),
    ]);
    expect(msgs.map((m) => m.kind)).toEqual(["text", "assembly-findings"]);
    expect(msgs[1]).toMatchObject({ failures: [], unchecked: [], notes: [note], kept: true });
  });

  it("keeps only the findings that are words", () => {
    const msgs = messagesFromBlocks([
      storedResult({ ok: false, assembly: { failures: [FAILURE, 3, "  "], unchecked: [null] } }),
    ]);
    expect(msgs[1]).toMatchObject({ failures: [FAILURE], unchecked: [] });
  });

  it("shows each refused build's findings in a turn, in the order it made them", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 21,
        role: "assistant",
        status: "error",
        version_id: null,
        blocks: [...toolCall("t1", refused("first")), ...toolCall("t2", refused("second"))],
      }),
    ]);
    expect(msgs).toEqual([
      { kind: "assembly-findings", id: "m21-a0", failures: ["first"], unchecked: [], kept: false },
      { kind: "assembly-findings", id: "m21-a1", failures: ["second"], unchecked: [], kept: false },
    ]);
  });

  it("puts a refused build's findings between the kept build's card and its guide", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 22,
        role: "assistant",
        version_id: 13,
        blocks: [
          ...toolCall("t1", refused(FAILURE)),
          ...toolCall("t2", { ok: true, assembly: { ok: true, failures: [], unchecked: [] } }),
          { kind: "text", text: "Fixed it." },
          { kind: "guide", input: { parts: ["base"], steps: ["Start with base."] } },
        ],
      }),
    ]);
    expect(msgs.map((m) => m.kind)).toEqual(["text", "result", "assembly-findings", "guide"]);
  });

  it("skips empty blocks and tool_use/tool_result blocks", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 5,
        role: "assistant",
        version_id: null,
        blocks: [
          { kind: "tool_use", id: "t1", name: "generate", input: {} },
          { kind: "tool_result", tool_use_id: "t1" },
        ],
      }),
    ]);
    expect(msgs).toEqual([]);
  });

  it("keeps an image block instead of discarding it as internal plumbing", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 12,
        role: "user",
        blocks: [{ kind: "image", media_type: "image/png", data: null, reading: "a bracket" }],
      }),
    ]);
    expect(msgs).toEqual([
      {
        kind: "image",
        id: "m12-i0",
        role: "user",
        messageId: 12,
        index: 0,
        mediaType: "image/png",
        reading: "a bracket",
      },
    ]);
  });

  it("renders both halves of an [image, text] turn, in that order", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 13,
        role: "user",
        blocks: [
          { kind: "image", media_type: "image/jpeg" },
          { kind: "text", text: "make this 40mm tall" },
        ],
      }),
    ]);
    expect(msgs.map((m) => m.kind)).toEqual(["image", "text"]);
    expect(msgs[1]).toMatchObject({ text: "make this 40mm tall" });
  });

  it("numbers a turn's images among themselves, skipping its other blocks", () => {
    // The attachment route serves by which image it is, so a text block sitting
    // between two pictures must not push the second one's index along.
    const msgs = messagesFromBlocks([
      msg({
        id: 14,
        role: "user",
        blocks: [
          { kind: "image", media_type: "image/png" },
          { kind: "text", text: "these two" },
          { kind: "image", media_type: "image/webp" },
        ],
      }),
    ]);
    expect(msgs.filter((m) => m.kind === "image")).toMatchObject([
      { index: 0, mediaType: "image/png" },
      { index: 1, mediaType: "image/webp" },
    ]);
  });

  it("tags each picture with the role of the turn it belongs to", () => {
    // Both sides arrive as bare image blocks, so without the role a render the
    // reviewer was shown is indistinguishable from a reference the user handed in.
    const msgs = messagesFromBlocks([
      msg({ id: 16, role: "user", blocks: [{ kind: "image", media_type: "image/png" }] }),
      msg({ id: 17, role: "assistant", blocks: [{ kind: "image", media_type: "image/png" }] }),
    ]);
    expect(msgs.map((m) => m.kind === "image" && m.role)).toEqual(["user", "assistant"]);
  });

  it("puts the assistant's renders after its account of the turn, before the card", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 18,
        role: "assistant",
        version_id: 21,
        blocks: [
          { kind: "text", text: "Built the bracket." },
          { kind: "image", media_type: "image/png", reading: "seen from the front" },
          { kind: "image", media_type: "image/png", reading: "seen from the right" },
        ],
      }),
    ]);
    expect(msgs.map((m) => m.kind)).toEqual(["text", "image", "image", "result"]);
  });

  it("leaves the media type and reading null when the block carries neither", () => {
    const msgs = messagesFromBlocks([msg({ id: 15, role: "user", blocks: [{ kind: "image" }] })]);
    expect(msgs[0]).toMatchObject({ kind: "image", mediaType: null, reading: null });
  });

  it("maps a thinking block to a collapsed thinking message before the text", () => {
    const msgs = messagesFromBlocks([
      msg({
        id: 8,
        role: "assistant",
        blocks: [
          { kind: "thinking", text: "let me reason" },
          { kind: "text", text: "Here you go." },
        ],
      }),
    ]);
    expect(msgs).toEqual([
      { kind: "thinking", id: "m8-t", text: "let me reason" },
      { kind: "text", id: "m8", role: "assistant", text: "Here you go." },
    ]);
  });
});

describe("liveTurnFromEvents", () => {
  it("accumulates text deltas into a single markdown string", () => {
    const events: ChatEvent[] = [
      { event: "turn_start" },
      { event: "text_delta", text: "Hello " },
      { event: "text_delta", text: "world" },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.text).toBe("Hello world");
  });

  it("accumulates codegen deltas into a single code string", () => {
    const events: ChatEvent[] = [
      { event: "tool_start", tool: "generate_model", label: "Modeling" },
      { event: "codegen_delta", text: "from build123d import *\n" },
      { event: "codegen_delta", text: "result = Box(1, 1, 1)\n" },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.codegen).toBe("from build123d import *\nresult = Box(1, 1, 1)\n");
  });

  it("maps nested tool_progress stages into staged-progress events", () => {
    const events: ChatEvent[] = [
      { event: "tool_start", tool: "generate", label: "Modeling" },
      { event: "tool_progress", stage: { event: "stage", phase: "build", status: "begin", attempt: 1 } },
      { event: "tool_progress", stage: { event: "stage", phase: "build", status: "ok", attempt: 1 } },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.stageEvents).toEqual([
      { event: "stage", phase: "build", status: "begin", attempt: 1 },
      { event: "stage", phase: "build", status: "ok", attempt: 1 },
    ]);
  });

  it("exposes the settled result and stop reason", () => {
    const events: ChatEvent[] = [
      { event: "tool_result", version_id: 12, ok: true, metrics: null, thumbnail: null, tool: "generate", error: null },
      { event: "turn_end", stop_reason: "end_turn" },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.result).toMatchObject({ versionId: 12, ok: true });
    expect(turn.stopReason).toBe("end_turn");
    expect(turn.done).toBe(true);
  });

  it("collects the assembly check's findings from a refused tool result, as not kept", () => {
    const events: ChatEvent[] = [
      {
        event: "tool_result", version_id: null, ok: false, metrics: null, thumbnail: null,
        tool: "generate_model", error: "assembly: ...",
        assembly_findings: { failures: [FAILURE], unchecked: [UNCHECKED] },
      },
      {
        event: "tool_result", version_id: 13, ok: true, metrics: null, thumbnail: null,
        tool: "edit_model", error: null, assembly_findings: null,
      },
    ];
    expect(liveTurnFromEvents(events).findings).toEqual([
      { failures: [FAILURE], unchecked: [UNCHECKED], kept: false },
    ]);
  });

  it("collects each refused tool result's findings, in order", () => {
    const refusal = (failure: string): ChatEvent => ({
      event: "tool_result", version_id: null, ok: false, metrics: null, thumbnail: null,
      tool: "generate_model", error: "assembly: ...",
      assembly_findings: { failures: [failure], unchecked: [] },
    });
    expect(liveTurnFromEvents([refusal("first"), refusal("second")]).findings).toEqual([
      { failures: ["first"], unchecked: [], kept: false },
      { failures: ["second"], unchecked: [], kept: false },
    ]);
  });

  it("collects the findings a kept tool result carries, as kept", () => {
    const events: ChatEvent[] = [
      {
        event: "tool_result", version_id: 13, ok: true, metrics: null, thumbnail: null,
        tool: "set_parameters", error: null, assembly_findings: { failures: [FAILURE], unchecked: [] },
      },
    ];
    expect(liveTurnFromEvents(events).findings).toEqual([
      { failures: [FAILURE], unchecked: [], kept: true },
    ]);
  });

  it.each([
    ["sends no field", {}],
    ["sends null", { assembly_findings: null }],
  ])("collects no findings off a refused tool result from a backend that %s", (_, extra) => {
    const events: ChatEvent[] = [
      {
        event: "tool_result", version_id: null, ok: false, metrics: null, thumbnail: null,
        tool: "generate_model", error: "assembly: ...", ...extra,
      },
    ];
    expect(liveTurnFromEvents(events).findings).toEqual([]);
  });

  it("captures a clarification event's questions and ends the turn", () => {
    const events: ChatEvent[] = [
      {
        event: "clarification",
        questions: [{ text: "Round or square?", options: ["round", "square"] }],
      },
      { event: "turn_end", stop_reason: "clarification" },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.clarification).toEqual([
      { text: "Round or square?", options: ["round", "square"] },
    ]);
    expect(turn.stopReason).toBe("clarification");
    expect(turn.done).toBe(true);
  });

  it("captures a plan event's ordered steps", () => {
    const events: ChatEvent[] = [
      { event: "plan", steps: ["sketch", "extrude", "fillet"] },
      { event: "tool_start", tool: "generate_model", label: "Generating model" },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.plan).toEqual(["sketch", "extrude", "fillet"]);
  });

  it("keeps a critique round's captures and the verdict written about them", () => {
    const events: ChatEvent[] = [
      { event: "tool_start", tool: "generate_model", label: "Modeling" },
      {
        event: "critique",
        attempt: 1,
        matches: false,
        feedback: "The bore is on the wrong face.",
        views: [
          { name: "front", png_b64: "Zm9udA==" },
          { name: "iso", png_b64: "aXNv" },
        ],
      },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.critique).toEqual({
      attempt: 1,
      matches: false,
      feedback: "The bore is on the wrong face.",
      views: [
        { name: "front", png_b64: "Zm9udA==" },
        { name: "iso", png_b64: "aXNv" },
      ],
    });
  });

  it("replaces an earlier critique round with the newest one", () => {
    const events: ChatEvent[] = [
      {
        event: "critique",
        attempt: 1,
        matches: false,
        feedback: "The bore is on the wrong face.",
        views: [{ name: "front", png_b64: "b25l" }],
      },
      {
        event: "critique",
        attempt: 2,
        matches: true,
        feedback: "",
        views: [{ name: "front", png_b64: "dHdv" }],
      },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.critique).toMatchObject({ attempt: 2, matches: true, feedback: "" });
    expect(turn.critique?.views).toEqual([{ name: "front", png_b64: "dHdv" }]);
  });

  it("leaves the critique null on a turn the reviewer never looked at", () => {
    const turn = liveTurnFromEvents([{ event: "turn_end", stop_reason: "end_turn" }]);
    expect(turn.critique).toBeNull();
  });

  it("reports an error event as a stopped/error state", () => {
    const events: ChatEvent[] = [{ event: "error", detail: "aborted" }];
    const turn = liveTurnFromEvents(events);
    expect(turn.error).toBe("aborted");
    expect(turn.done).toBe(true);
  });

  it("keeps a refusal's status on the turn, for its remedy", () => {
    const turn = liveTurnFromEvents([{ event: "error", detail: "Add a model key.", status: 402 }]);
    expect(turn.errorStatus).toBe(402);
  });

  it("gives an error inside a stream no status", () => {
    expect(liveTurnFromEvents([{ event: "error", detail: "aborted" }]).errorStatus).toBeNull();
  });

  it("never ends a turn on an error with nothing to say", () => {
    // An empty detail is falsy: the turn would end with no error shown at all.
    const turn = liveTurnFromEvents([{ event: "error", detail: "" }]);
    expect(turn.error).toBeTruthy();
    expect(turn.done).toBe(true);
  });

  it("captures queued steer messages so they render in the transcript", () => {
    const events: ChatEvent[] = [
      { event: "tool_result", version_id: 1, ok: true, metrics: null, thumbnail: null, tool: "generate_model", error: null },
      { event: "steer", text: "make it red" },
      { event: "text_delta", text: "done, now red" },
      { event: "turn_end", stop_reason: "end_turn" },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.steers).toEqual(["make it red"]);
  });

  it("accumulates thinking deltas into the live turn's thinking string", () => {
    const events: ChatEvent[] = [
      { event: "turn_start" },
      { event: "thinking_delta", text: "let me " },
      { event: "thinking_delta", text: "think" },
      { event: "text_delta", text: "answer" },
    ];
    const turn = liveTurnFromEvents(events);
    expect(turn.thinking).toBe("let me think");
    expect(turn.text).toBe("answer");
    expect(turn.done).toBe(false);
  });
});
