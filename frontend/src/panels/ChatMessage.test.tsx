import { fireEvent, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { Version } from "../api";
import { ToastProvider } from "../components";
import { StoreProvider } from "../state";
import type { AppState } from "../store";
import { renderWithProviders } from "../test/utils";
import { ChatMessage } from "./ChatMessage";
import { liveTurnFromEvents, type CritiqueRound, type LiveTurn, type ChatMessage as Msg } from "./chatModel";
import { registerChatRemedy } from "./chatRemedies";
import { onOpenPanel } from "./openPanel";
import { registerPanel, unregisterPanel } from "./registry";

function okVersion(): Version {
  return {
    id: 7, project_id: 1, prompt: "a cube", code: "result=...", ok: true, error: null,
    volume: 1, bbox: [1, 1, 1], created_at: "", parameters: {}, parent_version_id: null,
    plan_step: null, artifacts: [],
  };
}

// The component only invokes `app` inside event handlers we never trigger here.
const app = {} as Parameters<typeof ChatMessage>[0]["app"];

function msgElement(msg: Msg) {
  return <ChatMessage msg={msg} app={app} onRetry={() => {}} onEdit={() => {}} onAnswer={() => {}} />;
}

function renderMsg(msg: Msg, state: Partial<AppState> = {}) {
  return renderWithProviders(msgElement(msg), state);
}

function imageMsg(over: Partial<Extract<Msg, { kind: "image" }>> = {}): Msg {
  return {
    kind: "image",
    id: "m12-i0",
    role: "user",
    messageId: 12,
    index: 0,
    mediaType: "image/png",
    reading: null,
    ...over,
  };
}

function liveTurn(over: Partial<LiveTurn> = {}): LiveTurn {
  return {
    text: "", thinking: "", codegen: "", plan: null, steers: [], stageEvents: [],
    critique: null, result: null, clarification: null, stopReason: null, error: null,
    errorStatus: null, done: false, findings: [],
    ...over,
  };
}

function critiqueRound(over: Partial<CritiqueRound> = {}): CritiqueRound {
  return {
    attempt: 1,
    matches: false,
    feedback: "The bore is on the wrong face.",
    views: [
      { name: "front", png_b64: "Zm9udA==" },
      { name: "right", png_b64: "cmlnaHQ=" },
      { name: "top", png_b64: "dG9w" },
      { name: "iso", png_b64: "aXNv" },
    ],
    ...over,
  };
}

describe("ChatMessage", () => {
  it("renders the CadlessIcon solid as the assistant avatar", () => {
    const { container } = renderMsg({ kind: "assistant", id: "a7", version: okVersion() });
    const avatar = container.querySelector(".msg-avatar");
    expect(avatar).not.toBeNull();
    expect(avatar?.querySelector("svg path")).not.toBeNull();
    expect(avatar?.textContent).not.toContain("◆");
  });

  it("writes a house's recorded size and volume on its result card in metres", () => {
    const house = { ...okVersion(), volume: 158.058e9, bbox: [12400, 8400, 6900] as [number, number, number] };
    const { container } = renderMsg({ kind: "assistant", id: "a7", version: house });
    expect(container.querySelector(".result-metrics")?.textContent).toBe(
      "158.1 m³ · 12.4 × 8.4 × 6.9 m",
    );
  });

  it("offers no way to open the code from a result card", () => {
    const { container, queryByText } = renderMsg({ kind: "assistant", id: "a7", version: okVersion() });
    expect(queryByText(/code/i)).toBeNull();
    expect(container.innerHTML).not.toContain("result=...");
  });

  it("renders an assistant text block as markdown", () => {
    const { container } = renderMsg({
      kind: "text",
      id: "m1",
      role: "assistant",
      text: "a **cube** is ready",
    });
    expect(container.querySelector(".msg-assistant")).not.toBeNull();
    expect(container.querySelector("strong")?.textContent).toBe("cube");
  });

  it("renders a user text block as a plain bubble", () => {
    const { container } = renderMsg({ kind: "text", id: "m2", role: "user", text: "make a cube" });
    expect(container.querySelector(".msg-user")).not.toBeNull();
    expect(container.textContent).toContain("make a cube");
  });

  it("renders clarification questions with quick-reply chips", () => {
    const { container, getByText } = renderMsg({
      kind: "clarification",
      id: "m6",
      questions: [
        { text: "Metric or imperial?", options: ["mm", "in"] },
        { text: "Through-hole or blind?" },
      ],
    });
    expect(container.querySelector(".msg-assistant")).not.toBeNull();
    expect(getByText("Metric or imperial?")).not.toBeNull();
    expect(getByText("Through-hole or blind?")).not.toBeNull();
    // Chips render for the question that declared options.
    expect(getByText("mm")).not.toBeNull();
    expect(getByText("in")).not.toBeNull();
  });

  it("hands the answer to the composer when a chip is clicked", () => {
    const onAnswer = vi.fn();
    const { getByText } = renderWithProviders(
      <ChatMessage
        msg={{
          kind: "clarification",
          id: "m6",
          questions: [{ text: "Metric or imperial?", options: ["mm", "in"] }],
        }}
        app={app}
        onRetry={() => {}}
        onEdit={() => {}}
        onAnswer={onAnswer}
      />,
    );
    fireEvent.click(getByText("mm"));
    // One question has nothing to wait for: a tap answers it, as the bare
    // reply the turn's own bubble will read.
    expect(onAnswer).toHaveBeenCalledWith(
      [{ question: "Metric or imperial?", answer: "mm" }],
      "",
      "mm",
    );
  });

  const threeQuestions: Msg = {
    kind: "clarification",
    id: "m6",
    questions: [
      { text: "Metric or imperial?", options: ["mm", "in"], recommended: "mm" },
      { text: "Through-hole or blind?", options: ["through", "blind"] },
      { text: "What is it for?" },
    ],
  };

  function renderForm(onAnswer: Parameters<typeof ChatMessage>[0]["onAnswer"], msg = threeQuestions) {
    return renderWithProviders(
      <ChatMessage msg={msg} app={app} onRetry={() => {}} onEdit={() => {}} onAnswer={onAnswer} />,
    );
  }

  it("answers three questions with one submit, and none with a tap", () => {
    const onAnswer = vi.fn();
    const { getByRole, getByLabelText } = renderForm(onAnswer);
    fireEvent.click(getByRole("button", { name: "in" }));
    fireEvent.click(getByRole("button", { name: "blind" }));
    fireEvent.change(getByLabelText("What is it for?"), { target: { value: " a shelf bracket " } });
    // A tap picks; nothing has been sent, so the other questions are still open.
    expect(onAnswer).not.toHaveBeenCalled();
    expect(getByRole("button", { name: "in" })).toHaveAttribute("aria-pressed", "true");
    fireEvent.change(getByLabelText("Anything else"), { target: { value: "stainless" } });
    fireEvent.click(getByRole("button", { name: "Send answers" }));
    expect(onAnswer).toHaveBeenCalledTimes(1);
    expect(onAnswer).toHaveBeenCalledWith(
      [
        { question: "Metric or imperial?", answer: "in" },
        { question: "Through-hole or blind?", answer: "blind" },
        { question: "What is it for?", answer: "a shelf bracket" },
      ],
      "stainless",
      "1. in\n2. blind\n3. a shelf bracket\n\nstainless",
    );
  });

  it("marks the recommended option and no other", () => {
    const { getByRole } = renderForm(() => {});
    expect(getByRole("button", { name: "mm recommended" })).not.toBeNull();
    expect(getByRole("button", { name: "in" }).textContent).toBe("in");
    expect(getByRole("button", { name: "through" }).textContent).toBe("through");
  });

  it("sends only the questions answered, each by its own number", () => {
    const onAnswer = vi.fn();
    const { getByRole } = renderForm(onAnswer);
    expect(getByRole("button", { name: "Send answers" })).toBeDisabled();
    fireEvent.click(getByRole("button", { name: "through" }));
    // A second tap takes a pick back, and a tap on another option moves it.
    fireEvent.click(getByRole("button", { name: "through" }));
    expect(getByRole("button", { name: "Send answers" })).toBeDisabled();
    fireEvent.click(getByRole("button", { name: "through" }));
    fireEvent.click(getByRole("button", { name: "blind" }));
    fireEvent.click(getByRole("button", { name: "Send answers" }));
    expect(onAnswer).toHaveBeenCalledWith(
      [{ question: "Through-hole or blind?", answer: "blind" }],
      "",
      "2. blind",
    );
  });

  it("answers every question with its recommended option on Decide for me", () => {
    const onAnswer = vi.fn();
    const { getByRole } = renderForm(onAnswer);
    fireEvent.click(getByRole("button", { name: "in" }));
    fireEvent.click(getByRole("button", { name: "Decide for me" }));
    // The recommended option, else the first offered, else the model's choice;
    // whatever was picked before is not what was asked for.
    expect(onAnswer).toHaveBeenCalledWith(
      [
        { question: "Metric or imperial?", answer: "mm" },
        { question: "Through-hole or blind?", answer: "through" },
        { question: "What is it for?", answer: "Decide for me" },
      ],
      "",
      "1. mm\n2. through\n3. Decide for me",
    );
  });

  it("shows a form nothing can answer disabled", () => {
    const { getByRole, getByLabelText } = renderForm(null);
    expect(getByRole("button", { name: "in" })).toBeDisabled();
    expect(getByLabelText("What is it for?")).toBeDisabled();
    expect(getByLabelText("Anything else")).toBeDisabled();
    expect(getByRole("button", { name: "Decide for me" })).toBeDisabled();
  });

  it("renders a clarification that opens a turn as the same form", () => {
    // A provider that asks before anything was generated sends the event first.
    const turn = liveTurnFromEvents([
      { event: "clarification", questions: threeQuestions.kind === "clarification" ? threeQuestions.questions : [] },
    ]);
    const onAnswer = vi.fn();
    const { getByRole, container } = renderForm(onAnswer, { kind: "live-chat", id: "live-chat", turn });
    expect(container.querySelector("form.clarification")).not.toBeNull();
    expect(getByRole("button", { name: "mm recommended" })).not.toBeNull();
    fireEvent.click(getByRole("button", { name: "Decide for me" }));
    expect(onAnswer).toHaveBeenCalledTimes(1);
  });

  it("renders a persisted thinking block as a collapsed 'Thought' pane", () => {
    const { container, getByText, queryByText } = renderMsg({
      kind: "thinking",
      id: "m8-t",
      text: "deep reasoning here",
    });
    // The pane has a summary toggle and is collapsed by default (text hidden).
    expect(container.querySelector(".thinking-pane")).not.toBeNull();
    expect(getByText(/Thought/)).not.toBeNull();
    expect(queryByText("deep reasoning here")).toBeNull();
  });

  it("expands the thinking pane to reveal the reasoning when toggled", () => {
    const { container, getByText } = renderMsg({
      kind: "thinking",
      id: "m8-t",
      text: "deep reasoning here",
    });
    fireEvent.click(container.querySelector(".thinking-toggle")!);
    expect(getByText("deep reasoning here")).not.toBeNull();
  });

  it("renders a persisted plan as an ordered list", () => {
    const { container, getByText } = renderMsg({
      kind: "plan",
      id: "m9-p",
      steps: ["base plate", "bolt circle", "fillets"],
    });
    expect(container.querySelector(".msg-assistant")).not.toBeNull();
    const ol = container.querySelector("ol.plan-list");
    expect(ol).not.toBeNull();
    expect(ol?.querySelectorAll("li").length).toBe(3);
    expect(getByText("base plate")).not.toBeNull();
    expect(getByText("fillets")).not.toBeNull();
  });

  it("renders an assembly guide with its parts, steps and drawings", () => {
    const { container, getByText } = renderMsg({
      kind: "guide",
      id: "m9-g",
      versionId: 42,
      parts: ["base", "arm"],
      steps: ["Start with base.", "Fit arm to base."],
      frames: 2,
    });
    expect(container.querySelector("ol.plan-list")?.querySelectorAll("li").length).toBe(2);
    expect(getByText("Fit arm to base.")).not.toBeNull();
    const drawings = container.querySelectorAll(".assembly-guide-frames img");
    expect(drawings.length).toBe(2);
    // Addressed by index against the version, not by a URL kept in the
    // transcript, which would outlive the route that served it.
    expect(drawings[1].getAttribute("src")).toContain("/versions/42/artifacts/guide/1");
  });

  it("shows a stored turn's assembly findings, failures apart from the undecided", () => {
    const failure = "part 1 and part 2 share 40 mm^3 of interior volume";
    const undecided = "assembly order: part 2 and part 3 touch where the check cannot follow";
    const { getByRole } = renderMsg({
      kind: "assembly-findings",
      id: "m21-a0",
      failures: [failure],
      unchecked: [undecided],
      kept: false,
    });
    const box = getByRole("group", { name: "Assembly check" });
    within(box).getByText("On a build that was not kept.");
    expect(within(box).getByRole("list", { name: "Not accepted" }).textContent).toBe(failure);
    expect(within(box).getByRole("list", { name: "Could not be established" }).textContent).toBe(
      undecided,
    );
  });

  it("says when the build its findings are about was kept", () => {
    const { getByRole } = renderMsg({
      kind: "assembly-findings",
      id: "m21-a0",
      failures: ["left and right share 500.0 mm^3 of interior volume"],
      unchecked: [],
      kept: true,
    });
    const box = getByRole("group", { name: "Assembly check" });
    within(box).getByText("On the build that was kept.");
    expect(within(box).queryByText("On a build that was not kept.")).toBeNull();
  });

  it("shows what the check only noted under a heading of its own", () => {
    const note = "top touches no other part: it comes no closer than 1 mm to any of them";
    const { getByRole, queryByText } = renderMsg({
      kind: "assembly-findings",
      id: "m21-a0",
      failures: [],
      unchecked: [],
      notes: [note],
      kept: true,
    });
    const box = getByRole("group", { name: "Assembly check" });
    expect(within(box).getByRole("list", { name: "Noted, not a fault" }).textContent).toBe(note);
    expect(queryByText("Not accepted")).toBeNull();
  });

  it("leaves out a heading whose list is empty", () => {
    const { queryByText } = renderMsg({
      kind: "assembly-findings",
      id: "m21-a0",
      failures: ["part 1 does not fit the build volume"],
      unchecked: [],
      kept: false,
    });
    expect(queryByText("Could not be established")).toBeNull();
  });

  it("shows each of a live turn's assembly findings, in order", () => {
    const { getAllByRole } = renderMsg({
      kind: "live-chat",
      id: "live-chat",
      turn: liveTurn({
        findings: [
          { failures: ["part 2 is trapped by part 1"], unchecked: [], kept: false },
          { failures: ["part 3 does not fit the build volume"], unchecked: [], kept: true },
        ],
      }),
    });
    const boxes = getAllByRole("group", { name: "Assembly check" });
    expect(boxes.map((b) => within(b).getByRole("list").textContent)).toEqual([
      "part 2 is trapped by part 1",
      "part 3 does not fit the build volume",
    ]);
    within(boxes[1]).getByText("On the build that was kept.");
  });

  it("shows no assembly check on a live turn with no findings", () => {
    const { queryByRole } = renderMsg({
      kind: "live-chat",
      id: "live-chat",
      turn: liveTurn({ result: { versionId: 12, ok: true, error: null }, findings: [] }),
    });
    expect(queryByRole("group", { name: "Assembly check" })).toBeNull();
  });

  it("shows a turn refused before any stage ran as its sentence, not as a stalled build", () => {
    const { container, getByText } = renderMsg({
      kind: "live-chat",
      id: "live-chat",
      turn: liveTurn({ error: "Add a model key to chat.", done: true }),
    });
    expect(getByText("Add a model key to chat.")).not.toBeNull();
    expect(getByText("Retry")).not.toBeNull();
    expect(getByText("Edit prompt")).not.toBeNull();
    // A column of pending steps under a refusal reads as a build that stalled.
    expect(container.querySelector(".staged-steps")).toBeNull();
  });

  it("offers the build's remedy for the refusal ahead of Retry, opening its panel", () => {
    registerPanel("test-model-key", { label: "Model key", icon: null, render: () => null });
    const withdraw = registerChatRemedy(402, { label: "Add a model key", panel: "test-model-key" });
    const opened: string[] = [];
    const stopListening = onOpenPanel((id) => opened.push(id));
    try {
      const { container, getByText } = renderMsg({
        kind: "live-chat",
        id: "live-chat",
        turn: liveTurnFromEvents([{ event: "error", detail: "Add a model key to chat.", status: 402 }]),
      });
      const actions = container.querySelector(".staged-actions") as HTMLElement;
      expect(within(actions).getAllByRole("button").map((b) => b.textContent)).toEqual([
        "Add a model key",
        "Retry",
        "Edit prompt",
      ]);
      // One button to press first: Retry gives way to the remedy.
      expect(getByText("Retry")).not.toHaveClass("btn-primary");
      fireEvent.click(getByText("Add a model key"));
      expect(opened).toEqual(["test-model-key"]);
    } finally {
      stopListening();
      withdraw();
      unregisterPanel("test-model-key");
    }
  });

  it("offers no remedy for a refusal with a status none was registered for", () => {
    registerPanel("test-model-key", { label: "Model key", icon: null, render: () => null });
    const withdraw = registerChatRemedy(402, { label: "Add a model key", panel: "test-model-key" });
    try {
      const { queryByText } = renderMsg({
        kind: "live-chat",
        id: "live-chat",
        turn: liveTurnFromEvents([{ event: "error", detail: "Too many builds today.", status: 429 }]),
      });
      expect(queryByText("Add a model key")).toBeNull();
    } finally {
      withdraw();
      unregisterPanel("test-model-key");
    }
  });

  it("keeps the steps of a turn that failed after a stage ran", () => {
    const { container, getByText } = renderMsg({
      kind: "live-chat",
      id: "live-chat",
      turn: liveTurn({
        stageEvents: [{ event: "stage", phase: "build", status: "error", attempt: 1 }],
        error: "The build failed.",
        done: true,
      }),
    });
    expect(getByText("The build failed.")).not.toBeNull();
    expect(container.querySelector(".staged-steps")).not.toBeNull();
  });

  it("renders an assembly guide that has no drawings", () => {
    // A build whose release headings went unmeasured still has an order worth
    // reading, so the steps must not be gated on there being pictures.
    const { container, getByText } = renderMsg({
      kind: "guide",
      id: "m3-g",
      versionId: 7,
      parts: [],
      steps: ["Start with part 1."],
      frames: 0,
    });
    expect(getByText("Start with part 1.")).not.toBeNull();
    expect(container.querySelectorAll(".assembly-guide-frames img").length).toBe(0);
  });

  it("renders the live-turn plan as an ordered list ahead of the action card", () => {
    const turn: LiveTurn = {
      text: "",
      thinking: "",
      codegen: "",
      plan: ["sketch", "extrude"],
      steers: [],
      stageEvents: [{ event: "start", intent: "a bracket", max_tries: 3 }],
      critique: null,
      result: null,
      findings: [],
      clarification: null,
      stopReason: null,
      error: null,
      errorStatus: null,
      done: false,
    };
    const { container } = renderMsg({ kind: "live-chat", id: "live-chat", turn });
    const ol = container.querySelector("ol.plan-list");
    expect(ol).not.toBeNull();
    expect(ol?.querySelectorAll("li").length).toBe(2);
    // The plan list precedes the staged-progress action card in the DOM.
    const progress = container.querySelector(".staged-progress, .progress");
    if (progress && ol) {
      expect(ol.compareDocumentPosition(progress) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    }
  });

  it("streams the thinking pane open while a live turn is in flight", () => {
    const turn: LiveTurn = {
      text: "",
      thinking: "thinking out loud",
      codegen: "",
      plan: null,
      steers: [],
      stageEvents: [],
      critique: null,
      result: null,
      findings: [],
      clarification: null,
      stopReason: null,
      error: null,
      errorStatus: null,
      done: false,
    };
    const { container, getByText } = renderMsg({ kind: "live-chat", id: "live-chat", turn });
    // In flight: the pane is open so the streamed reasoning is visible.
    expect(container.querySelector(".thinking-pane")).not.toBeNull();
    expect(getByText("thinking out loud")).not.toBeNull();
  });

  it("collapses the live thinking pane once the turn completes", () => {
    const turn: LiveTurn = {
      text: "answer",
      thinking: "thinking out loud",
      codegen: "",
      plan: null,
      steers: [],
      stageEvents: [],
      critique: null,
      result: null,
      findings: [],
      clarification: null,
      stopReason: "end_turn",
      error: null,
      errorStatus: null,
      done: true,
    };
    const { container, queryByText } = renderMsg({ kind: "live-chat", id: "live-chat", turn });
    expect(container.querySelector(".thinking-pane")).not.toBeNull();
    // Collapsed once done: the reasoning text is hidden behind the summary.
    expect(queryByText("thinking out loud")).toBeNull();
  });

  it("shows a streaming cursor while the reply streams, gone once done", () => {
    const streaming = renderMsg({
      kind: "live-chat", id: "live-chat", turn: liveTurn({ text: "Hello", done: false }),
    });
    expect(streaming.container.querySelector(".stream-cursor")).not.toBeNull();

    const settled = renderMsg({
      kind: "live-chat", id: "live-chat", turn: liveTurn({ text: "Hello", done: true }),
    });
    expect(settled.container.querySelector(".stream-cursor")).toBeNull();
  });

  describe("codegen status", () => {
    // A streamed reply: a fence, then commented code, the newest comment
    // indented, closed by a full stop and trailed by spaces.
    const code = [
      "```python",
      "from build123d import *",
      "# Base plate with rounded corners",
      "plate = Box(40, 40, 4)",
      "    # Mounting holes through the plate.  ",
      "result = plate",
      "",
    ].join("\n");
    const codegenMsg = (codegen: string, done = false): Msg => ({
      kind: "live-chat", id: "live-chat", turn: liveTurn({ codegen, done }),
    });
    const phrase = (el: Element) => el.querySelector(".codegen-phrase")?.textContent;

    // Attributes included: no line of code may reach the DOM at all, not merely
    // stay out of the visible text.
    const holdsCode = (el: Element) =>
      ["build123d", "Box(40", "result =", "```"].some((s) => el.innerHTML.includes(s));

    it("shows one status line while codegen streams", () => {
      const { container } = renderMsg(codegenMsg(code));
      // The "Thinking…" placeholder must not sit beside it as a second line.
      const lines = container.querySelectorAll('[role="status"]');
      expect(lines).toHaveLength(1);
      expect(lines[0]).toHaveClass("codegen-status");
      expect(lines[0].querySelector("button")).toBeNull();
    });

    it("keeps every line of the streamed code out of the DOM", () => {
      const { container } = renderMsg(codegenMsg(code));
      expect(holdsCode(container)).toBe(false);
    });

    it("says what is being built in the model's words, from its newest comment", () => {
      const { container } = renderMsg(codegenMsg(code));
      expect(phrase(container)).toBe("Mounting holes through the plate");
    });

    it("reads a wrapped comment from its first line", () => {
      const wrapped = `${code}# Crank web joining the journals,\n# offset 5 mm from the pin\nweb = plate\n`;
      const { container } = renderMsg(codegenMsg(wrapped));
      expect(phrase(container)).toBe("Crank web joining the journals");
    });

    it("reads a ruled heading for its words, not its rules", () => {
      const ruled = `${code}# ----------\n# --- Ledge tabs ---\n# ----------\ntabs = plate\n`;
      const { container } = renderMsg(codegenMsg(ruled));
      expect(phrase(container)).toBe("Ledge tabs");
    });

    it("reads a heading drawn with box-drawing rules for its words", () => {
      const ruled = `${code}# ──────────\n# ── Tablet rest faces ────────\ntabs = plate\n`;
      const { container } = renderMsg(codegenMsg(ruled));
      expect(phrase(container)).toBe("Tablet rest faces");
    });

    it("keeps a comment block whole across a bare # separator", () => {
      const parted = `${code}# Hinge knuckle\n#\n# offset 2 mm for clearance\nknuckle = plate\n`;
      const { container } = renderMsg(codegenMsg(parted));
      expect(phrase(container)).toBe("Hinge knuckle");
    });

    it("leaves a comment out until its line is finished", () => {
      const { container } = renderMsg(codegenMsg(`${code}# Fillet the to`));
      expect(phrase(container)).toBe("Mounting holes through the plate");
    });

    it("says it is writing code until the model writes a comment", () => {
      const { container } = renderMsg(codegenMsg("```python\nfrom build123d import *\n"));
      expect(phrase(container)).toBe("Writing code");
    });

    // The same instance taking the next stretch of the stream, as a live turn does.
    function advance(live: ReturnType<typeof renderMsg>, msg: Msg) {
      live.rerender(
        <StoreProvider store={live.store}>
          <ToastProvider>{msgElement(msg)}</ToastProvider>
        </StoreProvider>,
      );
    }

    it("follows the stream as the next comment arrives", () => {
      const live = renderMsg(codegenMsg(code));
      advance(live, codegenMsg(`${code}# Fillet the top edges\n`));
      expect(phrase(live.container)).toBe("Fillet the top edges");
    });

    it("announces one fixed phrase in the live region and keeps the changing one from it", () => {
      const { container } = renderMsg(codegenMsg(code));
      const live = container.querySelector('[role="status"]');
      expect(live?.querySelector(".visually-hidden")?.textContent).toBe("Writing code");
      expect(live?.querySelector(".codegen-phrase")?.getAttribute("aria-hidden")).toBe("true");
    });

    const settled = "from build123d import *\nresult = Box(1, 1, 1)";

    it("settles to a fixed line count with no way to open the code", () => {
      const live = renderMsg(codegenMsg(code));
      advance(live, codegenMsg(settled, true));
      const status = live.container.querySelector(".codegen-status");
      expect(status?.textContent).toBe("Wrote 2 lines");
      expect(status?.querySelector("button")).toBeNull();
      expect(holdsCode(live.container)).toBe(false);
      fireEvent.click(status as Element);
      expect(holdsCode(live.container)).toBe(false);
    });

    it("announces the settled count from the live region already on screen", () => {
      // A region that appears with its text already in it is often not read out.
      const live = renderMsg(codegenMsg(code));
      const region = live.container.querySelector('[role="status"]');
      advance(live, codegenMsg(settled, true));
      expect(live.container.querySelector('[role="status"]')).toBe(region);
    });
  });

  it("fetches an attached picture from the attachment route, not from the block", () => {
    // The transcript hands back an image block with its `data` emptied, so a
    // renderer that inlined the payload would show nothing on every reload.
    const { container } = renderMsg(imageMsg({ index: 1 }), { activeProjectId: 3 });
    const img = container.querySelector("img");
    expect(img?.getAttribute("src")).toMatch(/\/projects\/3\/messages\/12\/attachments\/1$/);
    expect(img?.getAttribute("src")).not.toContain("base64");
  });

  it("puts the attached picture on the user's side of the thread", () => {
    // Under the assistant avatar it would read as something the model produced.
    const { container } = renderMsg(imageMsg(), { activeProjectId: 3 });
    expect(container.querySelector(".msg-user img")).not.toBeNull();
    expect(container.querySelector(".msg-assistant")).toBeNull();
  });

  it("uses the model's reading of the picture as its alt text", () => {
    const { container } = renderMsg(
      imageMsg({ reading: "a hand-drawn L-bracket with two holes" }),
      { activeProjectId: 3 },
    );
    expect(container.querySelector("img")?.getAttribute("alt")).toBe(
      "a hand-drawn L-bracket with two holes",
    );
  });

  it("names the kind of file in the alt text when no reading was written", () => {
    const { container } = renderMsg(imageMsg(), { activeProjectId: 3 });
    expect(container.querySelector("img")?.getAttribute("alt")).toBe(
      "Attached image (image/png)",
    );
  });

  it("gives the critique its own step in the staged progress list", () => {
    const { getByText } = renderMsg({
      kind: "live-chat",
      id: "live-chat",
      turn: liveTurn({
        stageEvents: [{ event: "stage", phase: "critique", status: "begin", attempt: 2 }],
      }),
    });
    expect(getByText("Review")).not.toBeNull();
  });

  it("keeps a reviewer's render out of the user's bubble", () => {
    // In the user bubble it reads as a reference the user supplied, which inverts
    // who made the part — the one thing the picture is there to show.
    const { container } = renderMsg(
      imageMsg({ role: "assistant", reading: "seen from the front" }),
      { activeProjectId: 3 },
    );
    expect(container.querySelector(".msg-user")).toBeNull();
    expect(container.querySelector(".msg-assistant img")).not.toBeNull();
  });

  it("describes a reviewer's render without calling it an attachment", () => {
    const { container } = renderMsg(imageMsg({ role: "assistant" }), { activeProjectId: 3 });
    expect(container.querySelector("img")?.getAttribute("alt")).toBe(
      "A render of the part this turn built (image/png)",
    );
  });

  it("renders a live critique round's views inline, each named in its alt text", () => {
    const { container } = renderMsg({
      kind: "live-chat", id: "live-chat", turn: liveTurn({ critique: critiqueRound() }),
    });
    const imgs = [...container.querySelectorAll(".critique-view")];
    expect(imgs.map((i) => i.getAttribute("alt"))).toEqual([
      "The part as built, seen from the front",
      "The part as built, seen from the right",
      "The part as built, seen from the top",
      "The part as built, seen from the iso",
    ]);
    // Live captures arrive as bytes, so there is no attachment route to ask.
    expect(imgs[0].getAttribute("src")).toBe("data:image/png;base64,Zm9udA==");
  });

  it("writes the reviewer's verdict as text rather than leaving it to colour", () => {
    const failed = renderMsg({
      kind: "live-chat", id: "live-chat", turn: liveTurn({ critique: critiqueRound({ attempt: 2 }) }),
    });
    const caption = failed.container.querySelector(".critique-verdict");
    expect(caption?.textContent).toBe("Review of attempt 2: The bore is on the wrong face.");
    failed.unmount(); // avoid cross-render query bleed (RTL queries bind to document.body)

    const matched = renderMsg({
      kind: "live-chat",
      id: "live-chat",
      turn: liveTurn({ critique: critiqueRound({ attempt: 3, matches: true, feedback: "" }) }),
    });
    expect(matched.container.querySelector(".critique-verdict")?.textContent).toBe(
      "Review of attempt 3: The render matches the request.",
    );
  });

  it("shows a Thinking placeholder before any content arrives", () => {
    const { container } = renderMsg({
      kind: "live-chat", id: "live-chat", turn: liveTurn(),  // streaming, nothing yet
    });
    expect(container.querySelector(".chat-thinking")).not.toBeNull();
    expect(container.textContent).toContain("Thinking");

    // Once text starts streaming, the placeholder gives way to the reply + cursor.
    const withText = renderMsg({
      kind: "live-chat", id: "live-chat", turn: liveTurn({ text: "Sure" }),
    });
    expect(withText.container.querySelector(".chat-thinking")).toBeNull();
    expect(withText.container.querySelector(".stream-cursor")).not.toBeNull();
  });

  it("drops the Thinking placeholder once a critique round is on screen", () => {
    // Stage events arrive in one burst after the tool settles, so mid-loop the
    // reviewer's renders are the only thing the turn has to show for itself.
    const { container } = renderMsg({
      kind: "live-chat", id: "live-chat", turn: liveTurn({ critique: critiqueRound() }),
    });
    expect(container.querySelector(".critique")).not.toBeNull();
    expect(container.querySelector(".chat-thinking")).toBeNull();
  });
});
