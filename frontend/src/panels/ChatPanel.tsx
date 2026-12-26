/** Right-side conversational panel: a scrolling transcript derived from the
 * version history + live SSE events, with the composer pinned at the bottom.
 * Owns the generate/refine/retry/recall logic (ported from the old PromptBar);
 * ChatComposer and ChatMessage are presentational. */
import { useEffect, useRef, useState } from "react";

import * as api from "../api";
import type { ClarificationAnswer } from "../api";

import { Button, IconButton } from "../components";
import { useActiveProject, useActiveVersion, useStoreSelector } from "../state";
import { useApp } from "../useApp";
import { ChatComposer, type ComposerAttachment } from "./ChatComposer";
import { ChatMessage, type OnAnswer } from "./ChatMessage";
import { type ChatMessage as Msg, type TurnFlags, answerable, chatTranscript } from "./chatModel";
import { EXAMPLE_PROMPTS } from "./examples";

function EmptyState({ onPick, disabled }: { onPick: (p: string) => void; disabled: boolean }) {
  return (
    <div className="chat-empty">
      <p className="chat-empty-title">Describe a part and I’ll model it.</p>
      <div className="examples" aria-label="Example prompts">
        {EXAMPLE_PROMPTS.map((ex) => (
          <button
            key={ex.title}
            className="example-chip"
            title={ex.prompt}
            disabled={disabled}
            onClick={() => onPick(ex.prompt)}
          >
            {ex.title}
          </button>
        ))}
      </div>
    </div>
  );
}

/** One row of the thread: a single message, or a round's captures gathered so
 * they can be laid out together.
 *
 * A settled round comes back as one `image` message per view rather than one
 * message holding four, so without this the four views are four rows and only
 * the first is on screen. Grouping here rather than in `chatTranscript` leaves
 * the transcript's message shape alone. The views of one round always share a `messageId` — they are the image
 * blocks of a single assistant message — and always arrive next to each
 * other, so a run is what identifies them. */
type ThreadRow = { kind: "one"; msg: Msg } | { kind: "captures"; key: string; msgs: Msg[] };

function threadRows(messages: Msg[]): ThreadRow[] {
  const rows: ThreadRow[] = [];
  for (let i = 0; i < messages.length; ) {
    const msg = messages[i];
    // `role` is what separates a render the model made from a reference the
    // user handed over; by this point both are just pictures.
    if (msg.kind !== "image" || msg.role === "user") {
      rows.push({ kind: "one", msg });
      i += 1;
      continue;
    }
    let end = i + 1;
    while (end < messages.length) {
      const next = messages[end];
      // No role check here: a run only continues within one `messageId`, and a
      // message has one role, so a picture that got this far cannot be the
      // user's. Testing for it again would be a condition nothing can make true.
      if (next.kind !== "image" || next.messageId !== msg.messageId) break;
      end += 1;
    }
    const run = messages.slice(i, end);
    // A single picture is not a comparison, and a lone grid cell is narrower
    // than the width it has today, so a run of one is left as its own row.
    rows.push(
      run.length > 1
        ? { kind: "captures", key: `captures-${msg.messageId}`, msgs: run }
        : { kind: "one", msg },
    );
    i = end;
  }
  return rows;
}

const NOTHING_OFFERED = { forge: false, assembly: false };

/** @param visible — whether this panel is actually on screen. It is not always:
 *  in the narrow layout the shell keeps the panel mounted and hides it, so that
 *  a half-typed prompt survives the drawer closing. Anything that measures or
 *  focuses has to wait for the panel to come back, because both are no-ops
 *  inside a `display: none` subtree and neither reports that it did nothing.
 *  @param collapseLabel — what the close control is called. The wide layout
 *  collapses to a strip and the narrow one closes a drawer, and a control that
 *  named the wrong one would be the only wrong word on the screen. */
export function ChatPanel({
  onCollapse,
  onReveal,
  visible = true,
  collapseLabel = "Collapse chat",
}: {
  onCollapse?: () => void;
  onReveal?: () => void;
  visible?: boolean;
  collapseLabel?: string;
}) {
  const app = useApp();
  const messagesData = useStoreSelector((s) => s.messages);
  const chatEvents = useStoreSelector((s) => s.chatEvents);
  const chatPending = useStoreSelector((s) => s.chatPending);
  const generating = useStoreSelector((s) => s.generating);
  const stopping = useStoreSelector((s) => s.stopping);
  const activeProjectId = useStoreSelector((s) => s.activeProjectId);
  const activeProject = useActiveProject();
  const recalled = useStoreSelector((s) => s.recalledPrompt);

  const [value, setValue] = useState("");
  // Per-turn forge opt-in: when on, the next turn races best-of-N for a
  // fresh generation (server gates it behind the global forge kill-switch too).
  const [forge, setForge] = useState(false);
  // Per-turn assembly opt-in: when on, the next turn asks for the part split into
  // interlocking pieces that each fit the saved printer's bed (server gates it
  // behind the global assembly kill-switch too). Independent of forge —
  // one turn may want splitting without racing candidates, or the other way round.
  // It starts from the model the turn edits, below, and the user switches it
  // either way from there.
  const [assembly, setAssembly] = useState(false);
  // Which of those opt-ins the server will act on. Each is offered only while
  // its switch is on: with the switch off the server ignores it, so the toggle
  // would change nothing about the turn. The switches are read from the print
  // capability rather than the settings, because it answers on every build: a
  // hosted build's front door may refuse every settings route, and reading the
  // switches there would leave its options hidden whatever they were. A switch that
  // cannot be read — the read refused, or a server older than the report — is
  // taken as off: hiding an option the server would honour costs one opt-in,
  // where offering one it ignores is the fault this fixes.
  const [offered, setOffered] = useState(NOTHING_OFFERED);
  useEffect(() => {
    let alive = true;
    api
      .fetchPrintCapability()
      .then((c) => {
        const next = { forge: c.forge_enabled === true, assembly: c.assembly_enabled === true };
        // Both off is how the panel starts, so there is nothing to set.
        if (alive && (next.forge || next.assembly)) setOffered(next);
      })
      .catch(() => {
        if (alive) setOffered(NOTHING_OFFERED);
      });
    return () => {
      alive = false;
    };
  }, []);
  // The model the next turn edits is the project's current version, not the one
  // on screen. One recorded as an assembly starts the option on while it is
  // offered: with the option off, a turn the orchestrator opens with a fresh
  // build is neither held to the bed nor recorded as an assembly. The option
  // starts again only when the project, that model, its record or the offer
  // changes, so the user's own switch stands until then, opening the same
  // project again included. While the project names a model whose record has
  // not arrived -- the moment after a turn built it -- the option stays as it
  // was, so a turn sent then does not go out without it; in another project it
  // starts off until the record arrives.
  const editedId = useStoreSelector(
    (s) => s.projects.find((p) => p.id === s.activeProjectId)?.current_version_id ?? null,
  );
  const edited = useStoreSelector((s) => s.versions.find((v) => v.id === editedId) ?? null);
  const editedIsAssembly = edited?.built_as_assembly === true;
  const awaitingRecord = editedId != null && edited == null;
  // What the option last started from: the project, the model, what its record
  // said (not an assembly while the record has yet to arrive), and whether the
  // option was offered.
  const startedFrom = useRef<{
    project: number | null;
    model: number | null;
    assembly: boolean;
    offered: boolean;
  } | null>(null);
  useEffect(() => {
    const from = startedFrom.current;
    const sameProject = from?.project === activeProjectId;
    if (awaitingRecord && sameProject) return;
    const unchanged =
      sameProject &&
      from?.model === editedId &&
      from?.assembly === editedIsAssembly &&
      from?.offered === offered.assembly;
    if (unchanged) return;
    startedFrom.current = {
      project: activeProjectId,
      model: editedId,
      assembly: editedIsAssembly,
      offered: offered.assembly,
    };
    setAssembly(offered.assembly && editedIsAssembly);
  }, [activeProjectId, editedId, editedIsAssembly, awaitingRecord, offered.assembly]);
  // Reference pictures for the next turn. Per-turn like forge, and held here
  // rather than in the composer so that clearing them is part of the same step
  // that clears the field once a turn has gone out.
  const [attachments, setAttachments] = useState<ComposerAttachment[]>([]);
  const lastText = useRef("");
  // The options the last turn went out with: those of a question it asks,
  // until the transcript reloads with its own record of them.
  const sentWith = useRef<TurnFlags | null>(null);
  const replay = useRef<() => void>(() => {});
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const threadRef = useRef<HTMLDivElement>(null);

  // Transcript = persisted block-based messages + the live POST /chat turn.
  const messages = chatTranscript(messagesData, chatEvents, generating, chatPending);

  // A version's prompt was recalled into the composer. Hidden, the focus call
  // below does nothing, so the shell is told to bring the panel back first and
  // the recall waits here for it — otherwise recalling from the rail while the
  // drawer is closed looks like nothing happened at all.
  useEffect(() => {
    if (recalled == null) return;
    if (!visible) {
      onReveal?.();
      return;
    }
    setValue(recalled);
    inputRef.current?.focus();
    app.clearRecalled();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recalled, visible]);

  // Stick to the newest message as the thread grows / streams. `visible` is a
  // dependency because a hidden thread has no layout: messages that arrive
  // while the drawer is closed would otherwise leave it scrolled to the oldest
  // one, which is where it opens. `stopping` is one too: the turn saying it is
  // stopping grows the thread without an event arriving to scroll it.
  useEffect(() => {
    if (!visible) return;
    const el = threadRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages.length, chatEvents.length, generating, stopping, visible]);

  // Catalog items are read-only, and the backend refuses a chat turn on one with
  // a 403. Follow the convention the other panels use (VersionsPanel rerun,
  // ParametersPanel edit) and take the control away rather than surfacing the
  // error. Taking it away silently is its own dead end, though, so the note
  // rendered just above the composer says why the field is dead and carries the
  // way out — the same place the user hits the wall, not up in the header.
  const readOnly = activeProject?.is_catalog === true;
  // A copy of an unverified preview would be an ordinary project made of files
  // this engine did not build, and the backend refuses it, so none is offered.
  const copyable = useActiveVersion()?.unverified !== true;

  function runChat(
    message: string,
    images: ComposerAttachment[] = [],
    answers: ClarificationAnswer[] = [],
    shown: string = message,
  ) {
    if (generating || activeProjectId == null || readOnly) return;
    lastText.current = shown;
    const opted = forge;
    const optedAssembly = assembly;
    sentWith.current = { forge: opted, assembly: optedAssembly };
    // A turn with no form is sent as it always was, with no argument for one.
    const send = () =>
      answers.length > 0
        ? app.chat(message, opted, images, optedAssembly, answers, shown)
        : app.chat(message, opted, images, optedAssembly);
    // Captured, not read from state on replay: Retry re-sends the turn that
    // failed, and by then the composer has been emptied of the very pictures
    // that turn was about — and the toggles may have been flipped since.
    replay.current = () => {
      if (generating || activeProjectId == null) return;
      send();
    };
    send();
  }
  // A clarification form answers through the same path as the composer, and is
  // disabled where the composer is: with no open project, or on a read-only
  // one. Only the last questions asked can be answered.
  const answer: OnAnswer | null =
    activeProjectId == null || readOnly
      ? null
      : (answers, note, shown) => runChat(note, [], answers, shown);
  const asking = answerable(messages);
  const lastId = asking?.id ?? null;
  // Questions that become answerable put the options of the turn that asked
  // on the toggles, so an answer goes out as the request it continues unless
  // the user switches one -- and what goes out is what the toggles show. From
  // the transcript where it keeps them; for a turn still on screen from its
  // events, from what this panel sent it with. A question stored without them
  // leaves the toggles as they are: what this panel last sent, perhaps in
  // another project, says nothing of the turn that asked it.
  // Once per question and per offer: the user's own switch stands after that,
  // and an option that comes on offer later starts from the question too. A
  // question is known by its project, its words and the options it was asked
  // with, not by its message: the same one is on screen from the turn's events
  // and again, under another id, from the transcript reloaded after them.
  const askedWith = asking?.turn ?? (asking?.live ? sentWith.current : null);
  const askedForge = askedWith?.forge;
  const askedAssembly = askedWith?.assembly;
  const askedWords = asking ? JSON.stringify(asking.questions.map((q) => q.text)) : null;
  const shownFor = useRef<string | null>(null);
  useEffect(() => {
    if (askedWords == null || askedForge === undefined || askedAssembly === undefined) return;
    const key = JSON.stringify([
      activeProjectId, askedWords, askedForge, askedAssembly, offered.forge, offered.assembly,
    ]);
    if (shownFor.current === key) return;
    shownFor.current = key;
    setForge(offered.forge && askedForge);
    setAssembly(offered.assembly && askedAssembly);
  }, [activeProjectId, askedWords, askedForge, askedAssembly, offered.forge, offered.assembly]);
  function submit() {
    const text = value.trim();
    // A picture on its own is a request the server accepts, so an empty field
    // with something attached still sends.
    if ((!text && attachments.length === 0) || generating || activeProjectId == null) return;
    runChat(text, attachments);
    setValue("");
    setAttachments([]);
  }
  // Queue a steer message mid-stream: distinct from submit/Stop. The
  // running turn injects it at its next agent-loop boundary.
  function queue() {
    const text = value.trim();
    if (!text || !generating || activeProjectId == null) return;
    void app.steerChat(text);
    setValue("");
  }
  function editLast() {
    setValue(lastText.current);
    inputRef.current?.focus();
  }

  const showEmpty = messages.length === 0 && !generating;

  return (
    <section className="chat" aria-label="Cadless">
      <header className="chat-head">
        <div className="chat-head-brand">
          <span className="chat-title">Cadless</span>
          {activeProject && (
            <>
              <span className="chat-title-sep" aria-hidden>
                /
              </span>
              <span className="chat-project" title={activeProject.name}>
                {activeProject.name}
                {activeProject.is_catalog && (
                  <span className="chat-project-badge">catalog</span>
                )}
              </span>
              {/* Provenance chip (#22): a clone links back to its baseline. */}
              {activeProject.derived_from_project_id != null && (
                <button
                  className="chat-derived-from"
                  aria-label={`Based on ${activeProject.derived_from_name ?? "original"}`}
                  title="Open the catalog item this project was customized from"
                  onClick={() =>
                    void app.selectProject(activeProject.derived_from_project_id!)
                  }
                >
                  based on {activeProject.derived_from_name ?? "original"}
                </button>
              )}
            </>
          )}
        </div>
        {onCollapse && (
          <IconButton label={collapseLabel} onClick={onCollapse}>
            ⟩
          </IconButton>
        )}
      </header>

      <div className="chat-thread" ref={threadRef}>
        {showEmpty ? (
          <EmptyState onPick={(p) => runChat(p)} disabled={activeProjectId == null || readOnly} />
        ) : (
          threadRows(messages).map((row) =>
            row.kind === "captures" ? (
              <div className="msg-captures" key={row.key}>
                {row.msgs.map((m) => (
                  <ChatMessage
                    key={m.id}
                    msg={m}
                    app={app}
                    onRetry={() => replay.current()}
                    onEdit={editLast}
                    // A round's captures are pictures: none asks anything.
                    onAnswer={null}
                  />
                ))}
              </div>
            ) : (
              <ChatMessage
                key={row.msg.id}
                msg={row.msg}
                app={app}
                onRetry={() => replay.current()}
                onEdit={editLast}
                onAnswer={row.msg.id === lastId ? answer : null}
              />
            ),
          )
        )}
      </div>

      {/* Customize-from-catalog (#22), moved down out of the header: the composer
          below is disabled, so the reason and the remedy belong next to it.
          Cloning switches into the editable copy, and this note goes with it. */}
      {readOnly && activeProject && (
        <div className="chat-readonly-note">
          {copyable ? (
            <>
              <p>Catalog items are read-only. Customize this item to edit it with chat.</p>
              <Button
                title="Clone into an editable copy and start modifying it"
                onClick={() =>
                  void app.cloneCatalogItem(activeProject.id, `${activeProject.name} (copy)`)
                }
              >
                Customize
              </Button>
            </>
          ) : (
            <p>This catalog item is an unverified preview, so it cannot be customized.</p>
          )}
        </div>
      )}

      <ChatComposer
        inputRef={inputRef}
        value={value}
        onChange={setValue}
        onSubmit={submit}
        onStop={app.stopChat}
        onQueue={queue}
        generating={generating}
        disabled={activeProjectId == null || readOnly}
        forge={forge}
        onToggleForge={offered.forge ? () => setForge((f) => !f) : undefined}
        assembly={assembly}
        onToggleAssembly={offered.assembly ? () => setAssembly((a) => !a) : undefined}
        attachments={attachments}
        onAttachmentsChange={setAttachments}
      />
    </section>
  );
}
