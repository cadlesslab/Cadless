import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import * as actions from "./actions";
import * as api from "./api";
import { Store, initialState } from "./store";
import { viewportStore } from "./viewport/viewportStore";

vi.mock("./api", async (orig) => ({
  ...(await orig<typeof import("./api")>()),
  listProjects: vi.fn(async () => []),
  listVersions: vi.fn(async () => []),
  getMessages: vi.fn(async () => []),
  streamChat: vi.fn(),
  stopChat: vi.fn(),
}));

function previewing() {
  viewportStore.showPreview({ url: "/depot/artifacts/c/v/a", title: "Bracket" });
}

describe("returning to this machine's own work ends a preview", () => {
  beforeEach(() => viewportStore.clearPreview());

  it("opening a project stops showing the preview", async () => {
    previewing();
    await actions.selectProject(new Store(), 3);
    expect(viewportStore.get().preview).toBeNull();
  });

  it("picking a version stops showing the preview", () => {
    previewing();
    actions.showVersion(new Store(), 11);
    expect(viewportStore.get().preview).toBeNull();
  });

  it("versions arriving — as they do when a generation finishes — stops it too", async () => {
    previewing();
    await actions.loadVersions(new Store(), 3);
    expect(viewportStore.get().preview).toBeNull();
  });

  it("leaves the viewport alone when there was no preview to end", () => {
    let calls = 0;
    const unsub = viewportStore.subscribe(() => calls++);
    actions.showVersion(new Store(), 11);
    unsub();
    expect(calls).toBe(0);
  });
});

describe("Stop on a running chat turn", () => {
  let signal: AbortSignal | undefined;
  let endStream: () => void = () => {};

  beforeEach(() => {
    // Like the real read, this one ends when the server ends the turn or when it
    // is aborted, and not before.
    vi.mocked(api.streamChat).mockImplementation((_pid, _msg, _onEvent, sig) => {
      signal = sig;
      return new Promise<void>((resolve) => {
        endStream = resolve;
        sig?.addEventListener("abort", () => resolve());
      });
    });
    vi.mocked(api.stopChat).mockResolvedValue({ stopping: true });
  });
  afterEach(() => vi.clearAllMocks());

  function running(): Store {
    const store = new Store({ ...initialState, activeProjectId: 1 });
    actions.chat(store, "a cube");
    return store;
  }

  it("sends a form's answers with the turn, and shows them as the turn's own words", () => {
    const store = new Store({ ...initialState, activeProjectId: 1 });
    const answers = [{ question: "Metric or imperial?", answer: "mm" }];
    actions.chat(store, "", false, [], true, answers, "1. mm");
    expect(store.get().chatPending).toBe("1. mm");
    expect(api.streamChat).toHaveBeenCalledWith(
      1, "", expect.any(Function), expect.any(Object), false, [], true, answers,
    );
    // A turn without a form goes out with no argument for one.
    endStream();
    const plain = running();
    expect(plain.get().chatPending).toBe("a cube");
    expect(vi.mocked(api.streamChat).mock.calls[1]).toHaveLength(7);
  });

  // Lets the stop request's answer land, and whatever it sets off run.
  const answered = () => new Promise((resolve) => setTimeout(resolve, 0));

  it("asks the server to stop the turn, and keeps reading it", async () => {
    const store = running();
    actions.stopChat(store);
    await answered();
    expect(api.stopChat).toHaveBeenCalledWith(1);
    expect(signal?.aborted).toBe(false);
  });

  it("says the turn is stopping from the first press until its stream ends", async () => {
    const store = running();
    actions.stopChat(store);
    await answered();
    expect(store.get().stopping).toBe(true);
    endStream();
    await answered();
    expect(store.get().stopping).toBe(false);
  });

  it("stops reading at once on a second press", async () => {
    const store = running();
    actions.stopChat(store);
    await answered();
    expect(signal?.aborted).toBe(false);
    actions.stopChat(store);
    expect(signal?.aborted).toBe(true);
  });

  it("stops reading at once when the server cannot take the request, as one from before the stop route", async () => {
    vi.mocked(api.stopChat).mockRejectedValueOnce(new api.ApiError(404, "Not Found"));
    const store = running();
    actions.stopChat(store);
    await answered();
    expect(signal?.aborted).toBe(true);
  });

  it("stops reading when the server has no turn left to stop", async () => {
    vi.mocked(api.stopChat).mockResolvedValueOnce({ stopping: false });
    const store = running();
    actions.stopChat(store);
    await answered();
    expect(signal?.aborted).toBe(true);
  });

  it("asks the project the turn runs in, though another is open now", async () => {
    const store = running();
    await actions.selectProject(store, 2);
    actions.stopChat(store);
    expect(api.stopChat).toHaveBeenCalledWith(1);
  });
});

describe("a chat turn refused before it streamed", () => {
  afterEach(() => vi.clearAllMocks());

  it("keeps the refusal's status beside its sentence", async () => {
    // The status is what a build's remedy is registered under, so a turn that
    // dropped it could show the sentence and never the way out.
    vi.mocked(api.streamChat).mockRejectedValueOnce(new api.ApiError(402, "Add a model key."));
    const store = new Store({ ...initialState, activeProjectId: 1 });
    actions.chat(store, "a cube");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(store.get().chatEvents).toContainEqual({
      event: "error",
      detail: "Add a model key.",
      status: 402,
    });
  });
});

describe("a version kept in solids alone has its parts read when it is shown", () => {
  const at = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
  const kept = [0, 1].map((index) => ({
    index, name: "wheel", path: [], color: null, solid: 0, location: at,
  }));
  /** As a project's list sends it: no part file, so no parts, and none kept. */
  const listed = (id: number) =>
    ({
      id,
      parts: [],
      parts_held: 2,
      artifacts: [{ kind: "solid_glb", bytes: 1, part: 0 }],
    }) as unknown as api.Version;

  it("reads the version shown and puts its parts on it", async () => {
    vi.mocked(api.listVersions).mockResolvedValueOnce([listed(7), listed(8)]);
    const read = vi
      .spyOn(api, "getVersion")
      .mockImplementation(async (id) => ({ ...listed(id), kept_parts: kept }));
    const store = new Store({ ...initialState, projects: [] });

    await actions.loadVersions(store, 3, 8);

    // Only the one shown: every version of a kit read would be the list's
    // weight over again.
    expect(read.mock.calls).toEqual([[8]]);
    expect(store.get().versions.map((v) => v.kept_parts)).toEqual([undefined, kept]);

    await actions.showVersion(store, 7);
    expect(store.get().versions.map((v) => v.kept_parts)).toEqual([kept, kept]);
    // And not again once it has them.
    await actions.showVersion(store, 7);
    expect(read).toHaveBeenCalledTimes(2);
    read.mockRestore();
  });

  it("reads the rest of a list longer than one answer holds, a page at a time", async () => {
    const part = (index: number) => ({ ...kept[0], index });
    const all = Array.from({ length: 5 }, (_, index) => part(index));
    vi.mocked(api.listVersions).mockResolvedValueOnce([listed(7)]);
    const read = vi.spyOn(api, "getVersion").mockImplementation(async (id) => ({
      ...listed(id),
      kept_parts: all.slice(0, 2),
      kept_parts_total: 5,
    }));
    const more = vi
      .spyOn(api, "getKeptParts")
      .mockImplementation(async (_id, start) => ({
        total: 5,
        start,
        parts: all.slice(start, start + 2),
      }));
    const store = new Store({ ...initialState, projects: [] });

    await actions.loadVersions(store, 3, 7);

    expect(more.mock.calls).toEqual([
      [7, 2],
      [7, 4],
    ]);
    expect(store.get().versions[0].kept_parts).toEqual(all);
    // Whole now, so showing it again reads nothing.
    await actions.showVersion(store, 7);
    expect(read).toHaveBeenCalledTimes(1);
    read.mockRestore();
    more.mockRestore();
  });

  it("stops at a page that brings none, and does not ask for that version again", async () => {
    vi.mocked(api.listVersions).mockResolvedValueOnce([listed(7)]);
    const read = vi.spyOn(api, "getVersion").mockImplementation(async (id) => ({
      ...listed(id),
      kept_parts: kept,
      kept_parts_total: 9,
    }));
    const more = vi
      .spyOn(api, "getKeptParts")
      .mockImplementation(async (_id, start) => ({
        total: 9,
        start,
        parts: [],
      }));
    const store = new Store({ ...initialState, projects: [] });

    await actions.loadVersions(store, 3, 7);
    await actions.showVersion(store, 7);

    expect(more).toHaveBeenCalledTimes(1);
    expect(read).toHaveBeenCalledTimes(1);
    expect(store.get().versions[0].kept_parts).toEqual(kept);
    read.mockRestore();
    more.mockRestore();
  });

  it("reads again a version that arrived with only the first of its parts", async () => {
    const short = {
      ...listed(7),
      kept_parts: kept.slice(0, 1),
      kept_parts_total: 2,
    };
    expect(api.lacksKeptParts(short)).toBe(true);
    expect(api.lacksKeptParts({ ...short, kept_parts: kept })).toBe(false);
  });

  it("never fails what waits on it, and says the parts could not be read", async () => {
    vi.mocked(api.listVersions).mockResolvedValue([listed(7)]);
    const read = vi
      .spyOn(api, "getVersion")
      .mockRejectedValueOnce(new api.ApiError(502, "Bad Gateway"))
      .mockImplementation(async (id) => ({ ...listed(id), kept_parts: kept, kept_parts_total: 2 }));
    const store = new Store({ ...initialState, projects: [] });

    // A project's load and a re-run wait on this: a failed read of the parts
    // is not their failure.
    await expect(actions.loadVersions(store, 3, 7)).resolves.toBeUndefined();
    expect(store.get().versions[0]).toMatchObject({ id: 7, kept_parts_unread: true });
    expect(store.get().activeVersionId).toBe(7);

    // Shown again, it is read again.
    await actions.showVersion(store, 7);
    expect(store.get().versions[0]).toMatchObject({ kept_parts: kept, kept_parts_unread: false });
    vi.mocked(api.listVersions).mockReset();
    read.mockRestore();
  });

  it("asks once of a server that sends none, and of no version that needs none", async () => {
    const plain = { id: 9, parts: [], artifacts: [] } as unknown as api.Version;
    vi.mocked(api.listVersions).mockResolvedValueOnce([listed(7), plain]);
    const read = vi.spyOn(api, "getVersion").mockImplementation(async (id) => listed(id));
    const store = new Store({ ...initialState, projects: [] });

    await actions.loadVersions(store, 3, 7);
    await actions.showVersion(store, 7);
    await actions.showVersion(store, 9);

    expect(read.mock.calls).toEqual([[7]]);
    read.mockRestore();
  });
});
