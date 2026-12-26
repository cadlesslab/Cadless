import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ChatEvent, MessageOut, Version } from "../api";
import * as api from "../api";
import { renderWithProviders } from "../test/utils";
import { ChatPanel } from "./ChatPanel";

// streamChat invokes onEvent with a quick error so the store populates and the
// live turn settles, without hitting the network refresh afterwards.
function failChat(_pid: number, _msg: string, onEvent: (e: ChatEvent) => void) {
  onEvent({ event: "tool_start", tool: "generate", label: "Modeling" });
  onEvent({
    event: "tool_progress",
    stage: { event: "stage", phase: "build", status: "error", attempt: 1, error: "boom" },
  });
  onEvent({ event: "error", detail: "boom" });
  return Promise.resolve();
}

vi.mock("../api", async (orig) => ({
  ...(await orig<typeof import("../api")>()),
  streamChat: vi.fn(failChat),
  stopChat: vi.fn(async () => ({ stopping: true })),
  listProjects: vi.fn(async () => []),
  listVersions: vi.fn(async () => []),
  getMessages: vi.fn(async () => []),
  fetchPrintCapability: vi.fn(async () => capabilityWith({})),
  // Mocked so a test can say no settings route was read.
  getSettings: vi.fn(async () => ({}) as api.SettingsStatus),
  cloneProject: vi.fn(async (_pid: number, name?: string) => ({
    id: 999, name: name ?? "copy", created_at: "", updated_at: "", current_version_id: null,
  })),
}));

const project = { id: 1, name: "P", created_at: "", updated_at: "", current_version_id: null };

// The print capability of a build that can be configured, naming only what a
// test sets; the hosted case overrides `can_configure`, which the panel must not
// consult.
function capabilityWith(fields: Partial<api.PrintCapability>): api.PrintCapability {
  return { can_configure: true, ...fields } as api.PrintCapability;
}

// Waits for the panel's capability read to land, so an option that is missing
// is the panel's answer rather than a read still in flight.
async function readsSettled() {
  await waitFor(() => expect(api.fetchPrintCapability).toHaveBeenCalled());
  await act(async () => {
    await Promise.allSettled(vi.mocked(api.fetchPrintCapability).mock.results.map((r) => r.value));
  });
}

function okVersion(): Version {
  return {
    id: 7, project_id: 1, prompt: "a cube", code: "result=...", ok: true, error: null,
    volume: 1, bbox: [1, 1, 1], created_at: "", parameters: {}, parent_version_id: null,
    plan_step: null, artifacts: [],
  };
}

function blockMessages(): MessageOut[] {
  return [
    { id: 1, seq: 1, role: "user", content: null, status: "ok", error: null, version_id: null, created_at: "", blocks: [{ kind: "text", text: "a cube" }] },
    { id: 2, seq: 2, role: "assistant", content: null, status: "ok", error: null, version_id: 7, created_at: "", blocks: [{ kind: "text", text: "Done — **here** it is" }] },
  ];
}

/** A turn as the transcript hands it back after a reload: the image block keeps
 * its shape but has shed its payload, so the picture has to be fetched.
 *
 * `pictures` is a parameter because the composer's file input takes several at
 * once, so a turn really can carry more than one — and a fixture of one lets
 * the run-of-one rule stand in for the rule that keeps a user's pictures out
 * of the assistant's grid. */
function turnWithImage(pictures = 1): MessageOut[] {
  return [
    {
      id: 20, seq: 1, role: "user", content: "make this", status: "ok", error: null,
      version_id: null, created_at: "",
      blocks: [
        ...Array.from({ length: pictures }, () => ({
          kind: "image" as const,
          media_type: "image/png",
          data: null,
          reading: "a hand-drawn bracket",
        })),
        { kind: "text", text: "make this" },
      ],
    },
  ];
}

/** Two settled rounds arriving next to each other, as separate messages. */
function twoRounds(): MessageOut[] {
  return [30, 31].map((id, seq) => ({
    id, seq: seq + 1, role: "assistant", content: null, status: "ok", error: null,
    version_id: null, created_at: "",
    blocks: Array.from({ length: 2 }, (_, n) => ({
      kind: "image" as const,
      media_type: "image/png",
      data: null,
      reading: `a render of the part this turn built, seen from view ${n}`,
    })),
  }));
}

/** A settled critique round as the transcript hands it back: one assistant
 * message whose blocks are the verdict plus one image per view. */
function settledRound(views = 4): MessageOut[] {
  return [
    {
      id: 30, seq: 1, role: "assistant", content: null, status: "ok", error: null,
      version_id: null, created_at: "",
      blocks: [
        { kind: "text", text: "Review of attempt 1: The render matches the request." },
        ...Array.from({ length: views }, (_, i) => ({
          kind: "image" as const,
          media_type: "image/png",
          data: null,
          reading: `a render of the part this turn built, seen from view ${i}`,
        })),
      ],
    },
  ];
}

function pngFile(name: string): File {
  return new File([new Uint8Array(4)], name, { type: "image/png" });
}

function attachIn(container: HTMLElement, file: File) {
  fireEvent.change(container.querySelector("input[type=file]") as HTMLInputElement, {
    target: { files: [file] },
  });
}

afterEach(() => vi.clearAllMocks());

describe("ChatPanel", () => {
  it("renders the panel header and aria-label as \"Cadless\"", () => {
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    expect(screen.getByRole("region", { name: "Cadless" })).toBeInTheDocument();
    expect(screen.queryByText("Chat")).not.toBeInTheDocument();
  });

  it("shows the active project title beside the Cadless brand", () => {
    const named = { ...project, name: "L-Shaped Mounting Bracket", is_catalog: true };
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [named] });
    expect(screen.getByText("L-Shaped Mounting Bracket")).toBeInTheDocument();
    expect(screen.getByText("catalog")).toBeInTheDocument();
  });

  it("offers Customize on an open catalog project, cloning + switching to the copy (#22)", async () => {
    const catalog = { ...project, name: "Spur Gear", is_catalog: true };
    const { store } = renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [catalog],
    });
    fireEvent.click(screen.getByRole("button", { name: "Customize" }));
    await screen.findByRole("button", { name: "Customize" }); // let the action settle
    expect(api.cloneProject).toHaveBeenCalledWith(1, "Spur Gear (copy)");
    await vi.waitFor(() => expect(store.get().activeProjectId).toBe(999));
  });

  it("drops the note and hands chat back once the clone is in place", async () => {
    const catalog = { ...project, name: "Spur Gear", is_catalog: true };
    const clone = { ...project, id: 999, name: "Spur Gear (copy)", is_catalog: false };
    // The refresh has to hand back the clone: with an empty project list the note
    // would vanish merely because nothing is active, which proves nothing about
    // the copy being editable.
    vi.mocked(api.listProjects).mockResolvedValueOnce([clone]);
    const { store } = renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [catalog],
    });
    fireEvent.click(screen.getByRole("button", { name: "Customize" }));
    await vi.waitFor(() => expect(store.get().activeProjectId).toBe(999));
    expect(document.querySelector(".chat-readonly-note")).toBeNull();
    expect(screen.getByPlaceholderText(/Describe or refine your part/)).toBeEnabled();
  });

  it("offers no Customize on an unverified preview, and says why", () => {
    const catalog = { ...project, name: "Spur Gear", is_catalog: true };
    const preview = { ...okVersion(), unverified: true };
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1, projects: [catalog], versions: [preview], activeVersionId: preview.id,
    });
    expect(screen.queryByRole("button", { name: "Customize" })).toBeNull();
    expect(screen.getByText(/unverified preview, so it cannot be customized/)).toBeInTheDocument();
  });

  it("hides Customize on ordinary (non-catalog) projects", () => {
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    expect(screen.queryByRole("button", { name: "Customize" })).toBeNull();
  });

  it("shows a based-on chip on clones that links back to the catalog item (#22)", async () => {
    const baseline = { ...project, id: 3, name: "Spur Gear", is_catalog: true };
    const clone = {
      ...project,
      id: 1,
      name: "Spur Gear (copy)",
      derived_from_project_id: 3,
      derived_from_name: "Spur Gear",
      derived_from_catalog_id: "spur-gear-1",
    };
    const { store } = renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [clone, baseline],
    });
    const chip = screen.getByRole("button", { name: "Based on Spur Gear" });
    expect(chip).toHaveTextContent(/based on\s+Spur Gear/i);
    fireEvent.click(chip);
    await vi.waitFor(() => expect(store.get().activeProjectId).toBe(3));
  });

  it("enables Send only with text + active project, and streams a chat turn on click", () => {
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    const btn = screen.getByRole("button", { name: "Send" });
    expect(btn).toBeDisabled();
    fireEvent.change(screen.getByPlaceholderText(/Describe or refine your part/), { target: { value: "a 10mm cube" } });
    expect(btn).toBeEnabled();
    fireEvent.click(btn);
    // Neither per-turn toggle is offered here => the turn opts into neither.
    expect(api.streamChat).toHaveBeenCalledWith(1, "a 10mm cube", expect.any(Function), expect.any(Object), false, [], false);
  });

  it("runs an example prompt from the empty state", () => {
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    fireEvent.click(screen.getByRole("button", { name: "Plate with hole" }));
    expect(api.streamChat).toHaveBeenCalledWith(1, expect.stringContaining("plate"), expect.any(Function), expect.any(Object), false, [], false);
  });

  it("opts the turn into forge mode when the Forge toggle is on", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ forge_enabled: true }));
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    fireEvent.click(await screen.findByRole("button", { name: /Forge/i }));
    fireEvent.change(screen.getByPlaceholderText(/Describe or refine your part/), { target: { value: "a cube" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(api.streamChat).toHaveBeenCalledWith(1, "a cube", expect.any(Function), expect.any(Object), true, [], false);
  });

  it("opts the turn into assembly output when the Assembly toggle is on", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    fireEvent.click(await screen.findByRole("button", { name: /Assembly/i }));
    fireEvent.change(screen.getByPlaceholderText(/Describe or refine your part/), { target: { value: "a cube" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    // The two per-turn opt-ins are independent: turning this one on must not
    // drag forge along with it, which a copy-pasted handler would do silently.
    expect(api.streamChat).toHaveBeenCalledWith(1, "a cube", expect.any(Function), expect.any(Object), false, [], true);
  });

  it.each([
    ["Assembly", "assembly_enabled", "Forge"],
    ["Forge", "forge_enabled", "Assembly"],
  ] as const)("offers the %s option while the server's switch for it is on", async (name, flag, other) => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ [flag]: true }));
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    expect(await screen.findByRole("button", { name: new RegExp(name) })).toBeInTheDocument();
    // Its own switch, not either one: the other option's switch is off.
    expect(screen.queryByRole("button", { name: new RegExp(other) })).toBeNull();
  });

  it.each([
    ["its switch is off", () => Promise.resolve(capabilityWith({ assembly_enabled: false, forge_enabled: false }))],
    ["the capability names no switch, as a server older than the fields", () => Promise.resolve(capabilityWith({}))],
    ["the capability read is refused", () => Promise.reject(new Error("401"))],
  ])("offers neither Assembly nor Forge when %s", async (_, answer) => {
    vi.mocked(api.fetchPrintCapability).mockImplementationOnce(answer);
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    await readsSettled();
    expect(screen.queryByRole("button", { name: /Assembly/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /Forge/i })).toBeNull();
  });

  it.each([
    ["Assembly", "assembly_enabled"],
    ["Forge", "forge_enabled"],
  ] as const)("offers %s on a build whose settings cannot be configured", async (name, flag) => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(
      capabilityWith({ can_configure: false, [flag]: true }),
    );
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    expect(await screen.findByRole("button", { name: new RegExp(name) })).toBeInTheDocument();
    // Such a build's front door may refuse every settings route.
    expect(api.getSettings).not.toHaveBeenCalled();
  });

  it("still offers the option when its mount effect runs twice, as under StrictMode", async () => {
    // StrictMode runs the mount effect, its cleanup and the effect again: the
    // option has to come from the second run's answer, which a read made once
    // per panel never gives.
    vi.mocked(api.fetchPrintCapability)
      .mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }))
      .mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    renderWithProviders(
      <StrictMode>
        <ChatPanel />
      </StrictMode>,
      { activeProjectId: 1, projects: [project] },
    );
    expect(await screen.findByRole("button", { name: /Assembly/i })).toBeInTheDocument();
  });

  // ---- the Assembly option starts from the model the next turn edits ----

  function built(id: number, asAssembly?: boolean): Version {
    return { ...okVersion(), id, ...(asAssembly === undefined ? {} : { built_as_assembly: asAssembly }) };
  }

  // The project's current version is the model the server edits; the one on
  // screen can be any other the user opened.
  function onModel(current: number, versions: Version[], viewing = current) {
    return {
      activeProjectId: 1,
      projects: [{ ...project, current_version_id: current }],
      versions,
      activeVersionId: viewing,
    };
  }

  function send(text: string) {
    fireEvent.change(screen.getByPlaceholderText(/Describe or refine your part/), { target: { value: text } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
  }

  async function assemblyOffered(): Promise<HTMLElement> {
    const toggle = await screen.findByRole("button", { name: /Assembly/i });
    await readsSettled();
    return toggle;
  }

  it("starts the Assembly option on for a model built as an assembly", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, onModel(7, [built(7, true)]));
    expect(await assemblyOffered()).toHaveAttribute("aria-pressed", "true");
    send("make it 450 mm wide");
    expect(api.streamChat).toHaveBeenCalledWith(1, "make it 450 mm wide", expect.any(Function), expect.any(Object), false, [], true);
  });

  it.each([
    ["was not", false],
    ["does not say whether it was", undefined],
  ])("starts it off for a model that %s built as one", async (_, asAssembly) => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, onModel(7, [built(7, asAssembly)]));
    expect(await assemblyOffered()).toHaveAttribute("aria-pressed", "false");
  });

  it.each([
    ["the model edited is an assembly and the one on screen is not", 7, 8, "true"],
    ["the one on screen is an assembly and the model edited is not", 8, 7, "false"],
  ])("follows the model the turn edits when %s", async (_, current, viewing, pressed) => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, onModel(current, [built(7, true), built(8, false)], viewing));
    expect(await assemblyOffered()).toHaveAttribute("aria-pressed", pressed);
  });

  it("asks for no assembly while the server's switch is off, even on one", async () => {
    renderWithProviders(<ChatPanel />, onModel(7, [built(7, true)]));
    await readsSettled();
    send("make it 450 mm wide");
    expect(api.streamChat).toHaveBeenCalledWith(1, "make it 450 mm wide", expect.any(Function), expect.any(Object), false, [], false);
  });

  it("keeps the user's own switch until the model the turn edits changes", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    const { store } = renderWithProviders(<ChatPanel />, onModel(7, [built(7, true)]));
    const toggle = await assemblyOffered();
    fireEvent.click(toggle);
    // The same model, its versions read again: the user's choice stands.
    act(() => store.set({ versions: [built(7, true)] }));
    expect(toggle).toHaveAttribute("aria-pressed", "false");
    // A new model to edit, recorded as an assembly, starts the option again.
    act(() => store.set({ projects: [{ ...project, current_version_id: 9 }], versions: [built(7, true), built(9, true)] }));
    expect(toggle).toHaveAttribute("aria-pressed", "true");
  });

  it("starts again when the same model's record changes", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    // A server older than the field sends none, so the model reads as not one.
    const { store } = renderWithProviders(<ChatPanel />, onModel(7, [built(7)]));
    const toggle = await assemblyOffered();
    expect(toggle).toHaveAttribute("aria-pressed", "false");
    act(() => store.set({ versions: [built(7, true)] }));
    expect(toggle).toHaveAttribute("aria-pressed", "true");
  });

  it("keeps the user's own switch when the open project is opened again", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    const { store } = renderWithProviders(<ChatPanel />, onModel(7, [built(7, true)]));
    const toggle = await assemblyOffered();
    fireEvent.click(toggle);
    // Opening a project empties its versions, then reads the same record back.
    act(() => store.set({ versions: [], activeVersionId: null }));
    act(() => store.set({ versions: [built(7, true)], activeVersionId: 7 }));
    expect(toggle).toHaveAttribute("aria-pressed", "false");
  });

  it("keeps the option while the model a turn built is on its way", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    const { store } = renderWithProviders(<ChatPanel />, onModel(7, [built(7, true)]));
    const toggle = await assemblyOffered();
    // A settling turn reads the project, naming the model it built, before the
    // versions that hold that model's record.
    act(() => store.set({ projects: [{ ...project, current_version_id: 9 }] }));
    expect(toggle).toHaveAttribute("aria-pressed", "true");
    act(() => store.set({ versions: [built(7, true), built(9, false)] }));
    expect(toggle).toHaveAttribute("aria-pressed", "false");
  });

  it("starts from the other project's model when the project changes", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    const other = { ...project, id: 2, name: "Q", current_version_id: 8 };
    const { store } = renderWithProviders(<ChatPanel />, {
      ...onModel(7, [built(7, false)]),
      projects: [{ ...project, current_version_id: 7 }, other],
    });
    const toggle = await assemblyOffered();
    fireEvent.click(toggle);
    // Opening a project empties the versions before its own arrive: the option
    // asked for in the other project does not carry over meanwhile.
    act(() => store.set({ activeProjectId: 2, versions: [], activeVersionId: null }));
    expect(toggle).toHaveAttribute("aria-pressed", "false");
    act(() => store.set({ versions: [built(8, true)], activeVersionId: 8 }));
    expect(toggle).toHaveAttribute("aria-pressed", "true");
  });

  it("starts again in another project, though neither has a model yet", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ assembly_enabled: true }));
    const { store } = renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project, { ...project, id: 2, name: "Q" }],
    });
    const toggle = await assemblyOffered();
    fireEvent.click(toggle);
    act(() => store.set({ activeProjectId: 2 }));
    expect(toggle).toHaveAttribute("aria-pressed", "false");
  });

  // ---- a clarification chip answers through the composer ----

  function clarifying(): MessageOut[] {
    return [
      { id: 1, seq: 1, role: "user", content: null, status: "ok", error: null, version_id: null, created_at: "", blocks: [{ kind: "text", text: "make it 450 mm wide" }] },
      {
        id: 2, seq: 2, role: "assistant", content: null, status: "ok", error: null, version_id: null, created_at: "",
        blocks: [{ kind: "clarification", input: { questions: [{ text: "Regenerate it?", options: ["Yes, regenerate it"] }] } }],
      },
    ];
  }

  it.each([
    ["a settled turn", { messages: clarifying() }],
    // A turn's events stay on screen until the transcript reloads after it.
    [
      "a turn still on screen",
      { chatEvents: [{ event: "clarification", questions: [{ text: "Regenerate it?", options: ["Yes, regenerate it"] }] }] as ChatEvent[] },
    ],
  ])("sends a chip's answer from %s with the composer's options", async (_, transcript) => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ forge_enabled: true, assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project], ...transcript });
    fireEvent.click(await screen.findByRole("button", { name: /Forge/i }));
    fireEvent.click(screen.getByRole("button", { name: /Assembly/i }));
    fireEvent.click(screen.getByRole("button", { name: "Yes, regenerate it" }));
    expect(api.streamChat).toHaveBeenCalledWith(
      1, "", expect.any(Function), expect.any(Object), true, [], true,
      [{ question: "Regenerate it?", answer: "Yes, regenerate it" }],
    );
  });

  it("answers three questions in one request, with the composer's options", async () => {
    const asked: MessageOut[] = [
      clarifying()[0],
      {
        ...clarifying()[1],
        blocks: [
          {
            kind: "clarification",
            input: {
              questions: [
                { text: "Metric or imperial?", options: ["mm", "in"], recommended: "mm" },
                { text: "Through-hole or blind?", options: ["through", "blind"] },
                { text: "What is it for?" },
              ],
            },
          },
        ],
      },
    ];
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ forge_enabled: true, assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project], messages: asked });
    fireEvent.click(await screen.findByRole("button", { name: /Assembly/i }));
    fireEvent.click(screen.getByRole("button", { name: "mm recommended" }));
    fireEvent.click(screen.getByRole("button", { name: "blind" }));
    fireEvent.change(screen.getByLabelText("What is it for?"), { target: { value: "a bracket" } });
    expect(api.streamChat).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Send answers" }));
    expect(api.streamChat).toHaveBeenCalledTimes(1);
    expect(api.streamChat).toHaveBeenCalledWith(
      1, "", expect.any(Function), expect.any(Object), false, [], true,
      [
        { question: "Metric or imperial?", answer: "mm" },
        { question: "Through-hole or blind?", answer: "blind" },
        { question: "What is it for?", answer: "a bracket" },
      ],
    );
  });

  function askedWith(turn: { assembly: boolean; forge: boolean }): MessageOut[] {
    const [said, asked] = clarifying();
    const block = { kind: "clarification" as const, input: { ...asked.blocks[0].input, turn } };
    return [said, { ...asked, blocks: [block] }];
  }

  it("shows the options of the turn that asked on the toggles, and sends them with the answer", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ forge_enabled: true, assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: askedWith({ assembly: true, forge: false }),
    });
    const assembly = await screen.findByRole("button", { name: /Assembly/i });
    await waitFor(() => expect(assembly).toHaveAttribute("aria-pressed", "true"));
    expect(screen.getByRole("button", { name: /Forge/i })).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(screen.getByRole("button", { name: "Yes, regenerate it" }));
    expect(api.streamChat).toHaveBeenCalledWith(
      1, "", expect.any(Function), expect.any(Object), false, [], true,
      [{ question: "Regenerate it?", answer: "Yes, regenerate it" }],
    );
  });

  it("sends an option the user switched off before answering as off", async () => {
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ forge_enabled: true, assembly_enabled: true }));
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: askedWith({ assembly: true, forge: true }),
    });
    const assembly = await screen.findByRole("button", { name: /Assembly/i });
    await waitFor(() => expect(assembly).toHaveAttribute("aria-pressed", "true"));
    fireEvent.click(assembly);
    fireEvent.click(screen.getByRole("button", { name: "Yes, regenerate it" }));
    expect(api.streamChat).toHaveBeenCalledWith(
      1, "", expect.any(Function), expect.any(Object), true, [], false,
      [{ question: "Regenerate it?", answer: "Yes, regenerate it" }],
    );
  });

  it("keeps a toggle the user switched when the same question arrives under another id", async () => {
    // A turn's question is on screen from its events, then again from the
    // reloaded transcript: one question, and the user's switch in between stands.
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ forge_enabled: true, assembly_enabled: true }));
    const asked = askedWith({ assembly: true, forge: false });
    const { store } = renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project], messages: asked });
    const assembly = await screen.findByRole("button", { name: /Assembly/i });
    await waitFor(() => expect(assembly).toHaveAttribute("aria-pressed", "true"));
    fireEvent.click(assembly);
    expect(assembly).toHaveAttribute("aria-pressed", "false");

    // Gone from the screen for a moment, as when the turn's events are cleared
    // before the transcript arrives, and back under the stored message's id.
    act(() => store.set({ messages: [asked[0]] }));
    act(() => store.set({ messages: [asked[0], { ...asked[1], id: 9, seq: 9 }] }));

    expect(screen.getByRole("button", { name: /Assembly/i })).toHaveAttribute("aria-pressed", "false");
  });

  it("leaves the toggles as they are for a question stored without its turn's options", async () => {
    // A question from before options were kept with it: what this panel last
    // sent, in whatever project, says nothing of the turn that asked it.
    vi.mocked(api.fetchPrintCapability).mockResolvedValueOnce(capabilityWith({ forge_enabled: true, assembly_enabled: true }));
    const { store } = renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    const assembly = await screen.findByRole("button", { name: /Assembly/i });
    fireEvent.click(assembly);
    send("a cube");
    expect(api.streamChat).toHaveBeenCalledWith(1, "a cube", expect.any(Function), expect.any(Object), false, [], true);
    await screen.findByRole("button", { name: "Retry" });
    fireEvent.click(assembly);
    expect(assembly).toHaveAttribute("aria-pressed", "false");

    act(() => store.set({ messages: clarifying(), chatEvents: [] }));

    await screen.findByRole("button", { name: "Yes, regenerate it" });
    expect(screen.getByRole("button", { name: /Assembly/i })).toHaveAttribute("aria-pressed", "false");
  });

  it("offers answers only to the questions the transcript ends on", () => {
    const later: MessageOut[] = [
      ...clarifying(),
      { id: 3, seq: 3, role: "user", content: null, status: "ok", error: null, version_id: null, created_at: "", blocks: [{ kind: "text", text: "never mind" }] },
    ];
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project], messages: later });
    expect(screen.getByRole("button", { name: "Yes, regenerate it" })).toBeDisabled();
  });

  it.each([
    ["a read-only project", { activeProjectId: 1, projects: [{ ...project, is_catalog: true }] }],
    ["no open project", { activeProjectId: null, projects: [] }],
  ])("offers no chip's answer on %s", (_, state) => {
    renderWithProviders(<ChatPanel />, { ...state, messages: clarifying() });
    expect(screen.getByRole("button", { name: "Yes, regenerate it" })).toBeDisabled();
  });

  it("retries a chip's answer, not the turn before it", async () => {
    // The transcript reloaded after the first turn still asks the question.
    vi.mocked(api.getMessages).mockResolvedValueOnce(clarifying());
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project], messages: clarifying() });
    send("a cube");
    await waitFor(() => expect(api.getMessages).toHaveBeenCalled());
    fireEvent.click(await screen.findByRole("button", { name: "Yes, regenerate it" }));
    // The default mock fails the turn, so Retry is on offer.
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }));
    const answered = [{ question: "Regenerate it?", answer: "Yes, regenerate it" }];
    expect(vi.mocked(api.streamChat).mock.calls.map((call) => [call[1], call[7]])).toEqual([
      ["a cube", undefined],
      ["", answered],
      ["", answered],
    ]);
  });

  it("renders the block-based transcript with markdown and a result card", () => {
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      versions: [okVersion()],
      activeVersionId: 7,
      messages: blockMessages(),
    });
    expect(screen.getByText("a cube")).toBeInTheDocument(); // user bubble
    expect(screen.getByText("here").tagName).toBe("STRONG"); // markdown bold
    expect(screen.getByText("v7").closest(".result-card")).not.toBeNull(); // result card
    // editable project => the result card offers Re-run
    expect(screen.getByRole("button", { name: "Re-run v7" })).toBeInTheDocument();
  });

  it("hides Re-run on transcript result cards of read-only catalog projects (#31)", () => {
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [{ ...project, is_catalog: true }],
      versions: [okVersion()],
      activeVersionId: 7,
      messages: blockMessages(),
    });
    expect(screen.getByText("v7").closest(".result-card")).not.toBeNull();
    expect(screen.queryByRole("button", { name: "Re-run v7" })).toBeNull();
    // recall stays available on catalog transcripts
    expect(screen.getByRole("button", { name: "Use v7 prompt" })).toBeInTheDocument();
  });

  it("takes chat away on read-only catalog projects rather than letting it 403", () => {
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [{ ...project, is_catalog: true }],
    });
    expect(screen.getByPlaceholderText(/Describe or refine your part/)).toBeDisabled();
    expect(screen.getByRole("button", { name: "Send" })).toBeDisabled();
    // The empty-state example prompts bypass the composer, so they must lose the
    // affordance too — not merely be inert on click.
    const example = screen.getByRole("button", { name: "Plate with hole" });
    expect(example).toBeDisabled();
    fireEvent.click(example);
    expect(api.streamChat).not.toHaveBeenCalled();
    // ...and the way forward is still on offer.
    expect(screen.getByRole("button", { name: "Customize" })).toBeInTheDocument();
  });

  it("puts the way forward beside the blocked composer, not up in the header", () => {
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [{ ...project, is_catalog: true }],
    });
    const customize = screen.getByRole("button", { name: "Customize" });
    // The note says why the composer is dead...
    const note = customize.closest(".chat-readonly-note");
    expect(note).not.toBeNull();
    expect(note).toHaveTextContent(/read-only/i);
    // ...and sits immediately before the composer it is explaining, so the
    // reason and the remedy land where the user actually got stuck.
    expect(note?.nextElementSibling).toHaveClass("composer");
    // The header keeps the badge but no longer duplicates the action.
    expect(customize.closest(".chat-head")).toBeNull();
    expect(screen.getByText("catalog")).toBeInTheDocument();
  });

  it("leaves ordinary projects without the read-only note", () => {
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    expect(document.querySelector(".chat-readonly-note")).toBeNull();
  });

  it("surfaces a streaming error and retries the last turn", async () => {
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    fireEvent.change(screen.getByPlaceholderText(/Describe or refine your part/), { target: { value: "a cube" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));
    expect(api.streamChat).toHaveBeenCalledTimes(1);
    expect(await screen.findByText("boom")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(api.streamChat).toHaveBeenCalledTimes(2);
  });

  it("sends a turn that is a picture and nothing else, then clears the chips", async () => {
    const { container } = renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
    });
    attachIn(container, pngFile("bracket.png"));

    // The chip is the acknowledgement that the file was taken.
    expect(await screen.findByText("bracket.png")).toBeInTheDocument();
    // ...and an empty field no longer means there is nothing to send.
    expect(screen.getByRole("button", { name: "Send" })).toBeEnabled();

    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    expect(api.streamChat).toHaveBeenCalledWith(
      1, "", expect.any(Function), expect.any(Object), false,
      [expect.objectContaining({ media_type: "image/png", name: "bracket.png" })],
      false,
    );
    // Cleared with the field: an attachment left behind would ride along with
    // the next turn, which is not what anybody meant by sending it.
    await waitFor(() => expect(screen.queryByText("bracket.png")).toBeNull());
  });

  it("carries the attachments of the turn being retried, not the emptied composer", async () => {
    const { container } = renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
    });
    attachIn(container, pngFile("bracket.png"));
    await screen.findByText("bracket.png");
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    // The default mock fails the turn, so Retry is on offer.
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }));

    expect(api.streamChat).toHaveBeenCalledTimes(2);
    const [, , , , , images] = vi.mocked(api.streamChat).mock.calls[1];
    expect(images).toEqual([expect.objectContaining({ name: "bracket.png" })]);
  });

  it("renders a reloaded turn's picture and its caption, in that order", () => {
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: turnWithImage(),
    });
    const bubbles = Array.from(document.querySelectorAll(".msg-user .msg-bubble"));
    expect(bubbles).toHaveLength(2);
    expect(bubbles[0].querySelector("img")).not.toBeNull();
    expect(bubbles[1].textContent).toBe("make this");
  });

  it("fetches that picture from the attachment route rather than from the block", () => {
    // The transcript sheds the bytes, so an `<img>` reading `data` off the block
    // would render nothing at all after a reload.
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: turnWithImage(),
    });
    const src = document.querySelector(".chat-thread img")?.getAttribute("src");
    expect(src).toMatch(/\/projects\/1\/messages\/20\/attachments\/0$/);
    expect(src).not.toContain("base64");
  });

  it("gathers a settled round's captures into one grid, not one row each", () => {
    // The views are evidence to be compared, so they have to be on screen
    // together. Flat, each is its own `.msg` row and the fourth is a scroll away.
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: settledRound(4),
    });
    const grids = document.querySelectorAll(".msg-captures");
    expect(grids).toHaveLength(1);
    expect(grids[0].querySelectorAll("img")).toHaveLength(4);
  });

  it("leaves a lone capture ungrouped, so it keeps the width it has today", () => {
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: settledRound(1),
    });
    expect(document.querySelector(".msg-captures")).toBeNull();
    expect(document.querySelector(".msg-assistant img")).not.toBeNull();
  });

  it("keeps the user's own pictures out of the capture grid", () => {
    // References the user attached are not views of what was built, and the
    // grid would drag them off the user's side of the thread and square them
    // off. Two of them, because with one the run-of-one rule answers first and
    // this test never reaches the rule it is named for.
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: turnWithImage(2),
    });
    expect(document.querySelector(".msg-captures")).toBeNull();
    expect(document.querySelectorAll(".msg-user img")).toHaveLength(2);
  });

  it("keeps two rounds' captures in separate grids", () => {
    // The run is identified by the message it came from. Two rounds sitting
    // next to each other must not merge into one eight-cell grid under a
    // single verdict.
    renderWithProviders(<ChatPanel />, {
      activeProjectId: 1,
      projects: [project],
      messages: twoRounds(),
    });
    const grids = document.querySelectorAll(".msg-captures");
    expect(grids).toHaveLength(2);
    expect(grids[0].querySelectorAll("img")).toHaveLength(2);
    expect(grids[1].querySelectorAll("img")).toHaveLength(2);
  });

  // A turn whose stream does not end on its own, so only Stop can end the read.
  function sendUnending(): () => AbortSignal | undefined {
    let signal: AbortSignal | undefined;
    vi.mocked(api.streamChat).mockImplementationOnce((_p, _m, _on, sig) => {
      signal = sig;
      return new Promise(() => {});
    });
    renderWithProviders(<ChatPanel />, { activeProjectId: 1, projects: [project] });
    send("a cube");
    return () => signal;
  }

  it("says the turn will stop after the current step once Stop is pressed", () => {
    sendUnending();
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    expect(screen.getByText("Stopping after the current step…")).toBeInTheDocument();
  });

  it("stops reading the in-flight turn when Stop is pressed again", () => {
    const signal = sendUnending();
    const stop = screen.getByRole("button", { name: "Stop" });
    fireEvent.click(stop);
    expect(signal()?.aborted).toBe(false);
    fireEvent.click(stop);
    expect(signal()?.aborted).toBe(true);
  });
});
