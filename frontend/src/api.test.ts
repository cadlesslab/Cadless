import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "./api";
import { registerRequestHeaders } from "./requestHeaders";

function mockFetch(status: number, body: unknown) {
  const fn = vi.fn().mockResolvedValue({
    ok: status >= 200 && status < 300,
    status,
    statusText: "x",
    json: async () => body,
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

/** A job already settled, for tests about what the import sends rather than
 * about reading it. */
const SETTLED_IMPORT = { id: "job-1", state: "done", result: { id: "l-bracket" } };

/** Answers `fetch` with each of `answers` in turn: a status and a body, with
 * headers if given, or an error for a request that never reached a server. */
function answerInTurn(...answers: ([number, unknown, Record<string, string>?] | Error)[]) {
  const fn = vi.fn();
  for (const answer of answers) {
    if (answer instanceof Error) {
      fn.mockRejectedValueOnce(answer);
      continue;
    }
    const [status, body, headers] = answer;
    fn.mockResolvedValueOnce({
      ok: status >= 200 && status < 300,
      status,
      statusText: "x",
      headers: new Headers(headers ?? {}),
      json: async () => body,
    });
  }
  vi.stubGlobal("fetch", fn);
  return fn;
}

describe("REST client", () => {
  it("listProjects GETs /projects and returns parsed JSON", async () => {
    const fetchFn = mockFetch(200, [{ id: 1, name: "P" }]);
    const out = await api.listProjects();
    expect(out[0].name).toBe("P");
    expect(fetchFn.mock.calls[0][0]).toMatch(/\/projects$/);
  });

  it("importCatalog sends the file as a package rather than as a form", async () => {
    // The server refuses every content type a form could have sent, which is
    // what makes a browser ask permission before another site posts one. This
    // header looks removable — `req` supplies a default — and dropping it would
    // have the app's own import refused with a 415.
    const fetchFn = mockFetch(202, SETTLED_IMPORT);
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    await api.importCatalog(file, "a".repeat(64));

    const [url, init] = fetchFn.mock.calls[0];
    expect(url).toMatch(/\/packages\/import\?/);
    expect(url).toContain("filename=l-bracket.cls");
    expect(url).toContain(`expected_digest=${"a".repeat(64)}`);
    expect(init.method).toBe("POST");
    // Read off `Headers` rather than off a key: names are case-insensitive, and
    // asking for one spelling of an object would pass while the other spelling
    // was also on the wire.
    expect(init.headers.get("content-type")).toBe("application/octet-stream");
    expect(init.body).toBe(file);
  });

  it("importCatalog reads the import's job until it is done", async () => {
    // The route answers before the rebuild; the item arrives on a later read.
    const fetchFn = answerInTurn(
      [202, { id: "job/1", state: "pending" }],
      [200, { id: "job/1", state: "pending" }],
      [200, { id: "job/1", state: "done", result: { id: "l-bracket", name: "L" } }],
    );
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    const out = await api.importCatalog(file, undefined, { pollMs: 0 });

    expect(out.id).toBe("l-bracket");
    expect(fetchFn).toHaveBeenCalledTimes(3);
    expect(fetchFn.mock.calls[1][0]).toMatch(/\/packages\/import\/job%2F1$/);
  });

  it("importCatalog reads past a connection or a proxy failing for now", async () => {
    // A laptop that slept, or a proxy restarting, says nothing about the import:
    // giving up on it there would report a failure for an import that lands.
    const fetchFn = answerInTurn(
      [202, { id: "job-1", state: "pending" }],
      new TypeError("Failed to fetch"),
      [502, { detail: "Bad Gateway" }],
      [504, { detail: "Gateway Timeout" }],
      [200, { id: "job-1", state: "done", result: { id: "l-bracket" } }],
    );
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    const out = await api.importCatalog(file, undefined, { pollMs: 0 });

    expect(out.id).toBe("l-bracket");
    expect(fetchFn).toHaveBeenCalledTimes(5);
  });

  it("importCatalog waits as long as a busy answer asks before reading again", async () => {
    vi.useFakeTimers();
    try {
      const fetchFn = answerInTurn(
        [202, { id: "job-1", state: "pending" }],
        [503, { detail: "busy" }, { "Retry-After": "5" }],
        [200, { id: "job-1", state: "done", result: { id: "l-bracket" } }],
      );
      const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

      const out = api.importCatalog(file, undefined, { pollMs: 10 });
      await vi.advanceTimersByTimeAsync(10);
      expect(fetchFn).toHaveBeenCalledTimes(2);
      await vi.advanceTimersByTimeAsync(4_900);
      expect(fetchFn).toHaveBeenCalledTimes(2);
      await vi.advanceTimersByTimeAsync(100);

      expect((await out).id).toBe("l-bracket");
      expect(fetchFn).toHaveBeenCalledTimes(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it("importCatalog reads again within half a minute however long a busy answer asks", async () => {
    // A Retry-After is the server's guess; a page that waited an hour on one
    // would sit on an import long settled.
    vi.useFakeTimers();
    try {
      const fetchFn = answerInTurn(
        [202, { id: "job-1", state: "pending" }],
        [503, { detail: "busy" }, { "Retry-After": "3600" }],
        [200, { id: "job-1", state: "done", result: { id: "l-bracket" } }],
      );
      const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

      const out = api.importCatalog(file, undefined, { pollMs: 10 });
      await vi.advanceTimersByTimeAsync(10);
      expect(fetchFn).toHaveBeenCalledTimes(2);
      await vi.advanceTimersByTimeAsync(30_000);

      expect((await out).id).toBe("l-bracket");
      expect(fetchFn).toHaveBeenCalledTimes(3);
    } finally {
      vi.useRealTimers();
    }
  });

  it("importCatalog stops reading a job the server no longer has", async () => {
    const fetchFn = answerInTurn(
      [202, { id: "job-1", state: "pending" }],
      [404, { detail: "There is no import by that id here." }],
    );
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    await expect(api.importCatalog(file, undefined, { pollMs: 0 })).rejects.toMatchObject({
      status: 404,
    });
    expect(fetchFn).toHaveBeenCalledTimes(2);
  });

  it("importCatalog stops reading once its caller has stopped waiting", async () => {
    const fetchFn = answerInTurn([202, { id: "job-1", state: "pending" }]);
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");
    const stop = new AbortController();

    const reading = api.importCatalog(file, undefined, { pollMs: 60_000, signal: stop.signal });
    await vi.waitFor(() => expect(fetchFn).toHaveBeenCalledTimes(1));
    stop.abort();

    await expect(reading).rejects.toBeDefined();
    expect(fetchFn).toHaveBeenCalledTimes(1);
  });

  it("importCatalog takes a server's item answered in the request as the import", async () => {
    // A server from before imports were jobs answers the POST with the item. Read
    // as a job, that is one never settled — and nothing at all reaches the panel.
    const fetchFn = answerInTurn([200, { id: "l-bracket", name: "L" }]);
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    const out = await api.importCatalog(file, undefined, { pollMs: 0 });

    expect(out).toEqual({ id: "l-bracket", name: "L" });
    expect(fetchFn).toHaveBeenCalledTimes(1);
  });

  it("importCatalog throws the refusal a job settled on", async () => {
    answerInTurn(
      [202, { id: "job-1", state: "pending" }],
      [200, { id: "job-1", state: "refused", status: 409, detail: "Something here is l-bracket." }],
    );
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    const refused = api.importCatalog(file, undefined, { pollMs: 0 });

    await expect(refused).rejects.toMatchObject({
      status: 409,
      message: "Something here is l-bracket.",
    });
  });

  it("importCatalog stops reading on an answer it cannot read, saying the import may still land", async () => {
    // A proxy's HTML page under a 2xx: asking again only reads it again.
    const fetchFn = vi
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 202,
        statusText: "x",
        headers: new Headers(),
        json: async () => ({ id: "job-1", state: "pending" }),
      })
      .mockResolvedValue({
        ok: true,
        status: 200,
        statusText: "x",
        headers: new Headers(),
        json: async () => {
          throw new SyntaxError("Unexpected token '<'");
        },
      });
    vi.stubGlobal("fetch", fetchFn);
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    const lost = await api.importCatalog(file, undefined, { pollMs: 0 }).catch((err) => err);
    expect(lost).toBeInstanceOf(api.ImportLost);
    expect(lost.reason).toBeInstanceOf(SyntaxError);
    expect(fetchFn).toHaveBeenCalledTimes(2);
  });

  it("importCatalog gives up on a server gone for longer than it can keep an import", async () => {
    vi.useFakeTimers();
    try {
      const fetchFn = vi
        .fn()
        .mockResolvedValueOnce({
          ok: true,
          status: 202,
          statusText: "x",
          headers: new Headers(),
          json: async () => ({ id: "job-1", state: "pending" }),
        })
        .mockRejectedValue(new TypeError("Failed to fetch"));
      vi.stubGlobal("fetch", fetchFn);
      const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

      // Its turn, its rebuild and its keeping after: 75 minutes at most.
      let settled = false;
      const outcome = api
        .importCatalog(file, undefined, { pollMs: 10 })
        .catch((err) => err)
        .finally(() => {
          settled = true;
        });
      await vi.advanceTimersByTimeAsync(70 * 60_000);
      expect(settled).toBe(false);
      await vi.advanceTimersByTimeAsync(6 * 60_000);
      const reads = fetchFn.mock.calls.length;
      await vi.advanceTimersByTimeAsync(10 * 60_000);

      const lost = await outcome;
      expect(lost).toBeInstanceOf(api.ImportLost);
      expect(lost.reason).toBeInstanceOf(TypeError);
      expect(fetchFn).toHaveBeenCalledTimes(reads);
    } finally {
      vi.useRealTimers();
    }
  });

  it("importCatalog does not count time the machine was asleep as the server failing", async () => {
    vi.useFakeTimers();
    try {
      const fetchFn = answerInTurn(
        [202, { id: "job-1", state: "pending" }],
        new TypeError("Failed to fetch"),
        new TypeError("Failed to fetch"),
        [200, { id: "job-1", state: "done", result: { id: "l-bracket" } }],
      );
      const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

      const out = api.importCatalog(file, undefined, { pollMs: 10 }).catch((err) => err);
      await vi.advanceTimersByTimeAsync(10);
      expect(fetchFn).toHaveBeenCalledTimes(2);
      // Asleep: the clock moves on and no timer runs.
      vi.setSystemTime(Date.now() + 80 * 60_000);
      await vi.advanceTimersByTimeAsync(60_000);

      expect((await out).id).toBe("l-bracket");
    } finally {
      vi.useRealTimers();
    }
  });

  it("importCatalog counts only the failing since the last read that answered", async () => {
    vi.useFakeTimers();
    try {
      const pending: [number, unknown] = [200, { id: "job-1", state: "pending" }];
      const fetchFn = answerInTurn(
        [202, { id: "job-1", state: "pending" }],
        new TypeError("Failed to fetch"),
        ...Array.from({ length: 80 }, () => pending),
        new TypeError("Failed to fetch"),
        [200, { id: "job-1", state: "done", result: { id: "l-bracket" } }],
      );
      const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

      const out = api.importCatalog(file, undefined, { pollMs: 60_000 }).catch((err) => err);
      await vi.advanceTimersByTimeAsync(90 * 60_000);

      expect((await out).id).toBe("l-bracket");
      expect(fetchFn).toHaveBeenCalledTimes(84);
    } finally {
      vi.useRealTimers();
    }
  });

  it("importCatalog never throws an empty refusal", async () => {
    // A detail that is empty or not a sentence reaches the panel as the status,
    // as it does from every other route.
    answerInTurn(
      [202, { id: "job-1", state: "pending" }],
      [200, { id: "job-1", state: "refused", status: 422, detail: [{ msg: "x" }] }],
    );
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    await expect(api.importCatalog(file, undefined, { pollMs: 0 })).rejects.toMatchObject({
      status: 422,
      message: "Request failed with status 422.",
    });
  });

  it("fetchHeldOrigins asks for every item held from one origin at once", async () => {
    // Its own route, and no paging: a panel marks a whole page of search results
    // against this, and a window over the catalog would silently mark only the
    // first hundred.
    const fetchFn = mockFetch(200, { items: [{ house_id: "l-bracket", catalog_id: "cat-1" }] });

    const out = await api.fetchHeldOrigins("depot");

    expect(out.items[0].catalog_id).toBe("cat-1");
    expect(fetchFn.mock.calls[0][0]).toMatch(/\/catalog\/origins\/depot$/);
  });

  it("fetchHeldOrigins escapes the origin it was given", async () => {
    // The kind reaches a path segment. It comes from a build's own registration
    // rather than from a user, but a key with a slash in it would otherwise
    // address a different route entirely and be answered as one.
    const fetchFn = mockFetch(200, { items: [] });

    await api.fetchHeldOrigins("a/b");

    expect(fetchFn.mock.calls[0][0]).toMatch(/\/catalog\/origins\/a%2Fb$/);
  });

  it("fetchCatalogOrigins reads the labels from the registry that decides them", async () => {
    const fetchFn = mockFetch(200, { origins: [{ key: "local", label: "Local" }] });

    const out = await api.fetchCatalogOrigins();

    expect(out.origins[0].label).toBe("Local");
    expect(fetchFn.mock.calls[0][0]).toMatch(/\/catalog\/origins$/);
  });

  it("fetchCatalog carries the origin filter through to the query", async () => {
    const fetchFn = mockFetch(200, { items: [], sources: [] });

    await api.fetchCatalog({ source: "depot", limit: 24 });

    expect(fetchFn.mock.calls[0][0]).toContain("source=depot");
  });

  it("createProject POSTs the name", async () => {
    const fetchFn = mockFetch(201, { id: 2, name: "New" });
    await api.createProject("New");
    const [, init] = fetchFn.mock.calls[0];
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ name: "New" });
  });

  it("branchFromVersion POSTs the source version to /projects/{id}/branch", async () => {
    const fetchFn = mockFetch(201, {
      id: 9, name: "Origin (branch)", current_version_id: 5, branched_from_version_id: 4,
    });
    const out = await api.branchFromVersion(2, 4);
    const [url, init] = fetchFn.mock.calls[0];
    expect(url).toMatch(/\/projects\/2\/branch$/);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({ version_id: 4 });
    expect(out.id).toBe(9);
    expect(out.branched_from_version_id).toBe(4);
  });

  it("generate POSTs the prompt to the project", async () => {
    const fetchFn = mockFetch(200, { ok: true, attempt_count: 1, version: {} });
    await api.generate(7, "a cube");
    const [url, init] = fetchFn.mock.calls[0];
    expect(url).toMatch(/\/projects\/7\/generate$/);
    expect(JSON.parse(init.body)).toEqual({ prompt: "a cube" });
  });

  it("deleteProject handles 204 (no body)", async () => {
    mockFetch(204, undefined);
    await expect(api.deleteProject(3)).resolves.toBeUndefined();
  });

  it("throws ApiError with detail on non-2xx", async () => {
    mockFetch(404, { detail: "project not found" });
    await expect(api.getProject(99)).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      message: "project not found",
    });
  });

  it("never shows a structured detail as [object Object]", async () => {
    // The framework's own 422 carries a list of objects under `detail`, and an
    // `Error` built from one says "[object Object]".
    mockFetch(422, { detail: [{ loc: ["body", "prompt"], msg: "field required" }] });
    // Skipped for the reason phrase, which `mockFetch` sets to "x".
    await expect(api.getProject(99)).rejects.toMatchObject({ status: 422, message: "x" });
  });

  it("skips a blank detail for the reason phrase", async () => {
    mockFetch(409, { detail: "  " });
    await expect(api.getProject(99)).rejects.toMatchObject({ status: 409, message: "x" });
  });

  it("refine POSTs prior_version_id + delta_prompt", async () => {
    const fetchFn = mockFetch(200, { ok: true, attempt_count: 1, version: {} });
    await api.refine(7, 42, "make the hole 8 mm");
    const [url, init] = fetchFn.mock.calls[0];
    expect(url).toMatch(/\/projects\/7\/generate$/);
    expect(JSON.parse(init.body)).toEqual({
      prior_version_id: 42,
      delta_prompt: "make the hole 8 mm",
    });
  });

  it("reparametrize POSTs param overrides", async () => {
    const fetchFn = mockFetch(200, { ok: true, error: null, version: {} });
    await api.reparametrize(42, { hole_dia: 8 });
    const [url, init] = fetchFn.mock.calls[0];
    expect(url).toMatch(/\/versions\/42\/reparametrize$/);
    expect(JSON.parse(init.body)).toEqual({ params: { hole_dia: 8 } });
  });

  it("stopChat POSTs an empty JSON object to /projects/{id}/chat/stop", async () => {
    const fetchFn = mockFetch(202, { stopping: true });
    await api.stopChat(4);
    const [url, init] = fetchFn.mock.calls[0];
    expect(url).toMatch(/\/projects\/4\/chat\/stop$/);
    expect(init.method).toBe("POST");
    expect(init.headers.get("Content-Type")).toBe("application/json");
    expect(JSON.parse(init.body)).toEqual({});
  });

  it("builds artifact URLs for every format", () => {
    expect(api.stepUrl(5)).toMatch(/\/versions\/5\/artifacts\/step$/);
    expect(api.artifactUrl(5, "stl")).toMatch(/\/versions\/5\/artifacts\/stl$/);
    expect(api.artifactUrl(5, "obj")).toMatch(/\/versions\/5\/artifacts\/obj$/);
  });

  it("getAssemblyMotion asks for the version's assembly under the API base", async () => {
    const payload: api.AssemblyMotion = {
      order: [0, 1],
      releases: [[], [0, 0, 1]],
      stretch: [1, 1],
      explode_fraction: 0.35,
    };
    const fetchFn = mockFetch(200, payload);

    const out = await api.getAssemblyMotion({ id: 7 });

    expect(fetchFn.mock.calls[0][0]).toBe(`${api.BASE}/versions/7/artifacts/assembly`);
    expect(out).toEqual(payload);
  });

  it("getAssemblyMotion asks an unverified preview's own route", async () => {
    const fetchFn = mockFetch(200, {});

    await api.getAssemblyMotion({ id: 7, unverified: true });

    expect(fetchFn.mock.calls[0][0]).toBe(`${api.BASE}/versions/7/preview/assembly`);
  });

  describe("drawnUrl", () => {
    it("draws an unverified preview from its own route, and only that", () => {
      // The artifact routes refuse a preview's files, and the preview route
      // serves nothing else, so one address is right for each.
      const preview = { id: 5, unverified: true };
      expect(api.drawnUrl(preview, "glb")).toBe(`${api.BASE}/versions/5/preview/glb`);
      expect(api.drawnUrl(preview, "glb", 2)).toBe(`${api.BASE}/versions/5/preview/glb/2`);
      expect(api.drawnUrl(preview, "assembly_glb")).toBe(
        `${api.BASE}/versions/5/preview/assembly_glb`,
      );
    });

    it("draws every other version from where its files have always been", () => {
      for (const version of [{ id: 5 }, { id: 5, unverified: false }]) {
        expect(api.drawnUrl(version, "glb")).toBe(`${api.BASE}/versions/5/artifacts/glb`);
        expect(api.drawnUrl(version, "glb", 2)).toBe(`${api.BASE}/versions/5/artifacts/glb/2`);
        expect(api.drawnUrl(version, "assembly_glb")).toBe(
          `${api.BASE}/versions/5/artifacts/assembly_glb`,
        );
      }
    });
  });

  describe("hasAssemblyMotion", () => {
    const withRows = (kinds: string[]) =>
      ({
        artifacts: kinds.map((kind) => ({ kind, bytes: 1, part: 0 })),
      }) as unknown as api.Version;

    it("is true for a version that carries an assembly row", () => {
      expect(api.hasAssemblyMotion(withRows(["glb", "assembly"]))).toBe(true);
    });

    it("is false for a version that carries none", () => {
      // A guide is drawn from the same measurements but is not the motion, and
      // a version from before the motion was written has the guide alone.
      expect(api.hasAssemblyMotion(withRows(["glb", "step", "guide"]))).toBe(false);
    });

    it("is not answered by a whole-assembly file", () => {
      expect(api.hasAssemblyMotion(withRows(["glb", "assembly_glb", "assembly_step"]))).toBe(
        false,
      );
    });
  });

  describe("whole-assembly files", () => {
    const withRows = (kinds: string[]) =>
      ({
        artifacts: kinds.map((kind) => ({ kind, bytes: 1, part: 0 })),
      }) as unknown as api.Version;

    it("are found on the version's own rows", () => {
      expect(api.hasWholeAssembly(withRows(["glb", "assembly_glb"]), "assembly_glb")).toBe(true);
      expect(api.hasWholeAssembly(withRows(["glb", "assembly"]), "assembly_glb")).toBe(false);
    });
  });
});

describe("SSE client", () => {
  it("parses events, opens the right URL, and closes on done", () => {
    const events: api.ProgressEvent[] = [];
    const closed = vi.fn();
    const captured: FakeES[] = [];

    class FakeES {
      onmessage: ((e: { data: string }) => void) | null = null;
      onerror: ((e: Event) => void) | null = null;
      close = closed;
      constructor(public url: string) {
        captured.push(this);
      }
    }
    vi.stubGlobal("EventSource", FakeES as unknown as typeof EventSource);

    api.streamGenerate(2, "a rod", (e) => events.push(e));
    const stream = captured[0];
    expect(stream.url).toContain("/projects/2/generate/stream?prompt=a%20rod");

    stream.onmessage?.({ data: JSON.stringify({ event: "start", intent: "rod", max_tries: 3 }) });
    stream.onmessage?.({
      data: JSON.stringify({ event: "done", version_id: 9, ok: true, attempt_count: 1 }),
    });

    expect(events.some((e) => e.event === "start")).toBe(true);
    expect(events.some((e) => e.event === "done")).toBe(true);
    expect(closed).toHaveBeenCalled();
  });

  it("streamRefine opens the refine URL with prior_version_id + delta_prompt", () => {
    const captured: { url: string }[] = [];
    class FakeES {
      onmessage: ((e: { data: string }) => void) | null = null;
      onerror: ((e: Event) => void) | null = null;
      close = vi.fn();
      constructor(public url: string) {
        captured.push(this);
      }
    }
    vi.stubGlobal("EventSource", FakeES as unknown as typeof EventSource);

    api.streamRefine(2, 9, "make it bigger", () => {});
    expect(captured[0].url).toContain(
      "/projects/2/generate/stream?prior_version_id=9&delta_prompt=make%20it%20bigger",
    );
  });
});

/** Build a Response whose body streams the given SSE text lines. */
function sseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder();
  let i = 0;
  const body = {
    getReader() {
      return {
        read: async () =>
          i < chunks.length
            ? { done: false, value: encoder.encode(chunks[i++]) }
            : { done: true, value: undefined },
        releaseLock() {},
        cancel() {},
      };
    },
  };
  return { ok: true, status: 200, body } as unknown as Response;
}

describe("chat SSE client", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("POSTs the message and parses turn events", async () => {
    const fetchFn = vi.fn().mockResolvedValue(
      sseResponse([
        'data: {"event":"turn_start"}\n\n',
        'data: {"event":"text_delta","text":"hi"}\n\n',
        'data: {"event":"turn_end","stop_reason":"end_turn"}\n\n',
      ]),
    );
    vi.stubGlobal("fetch", fetchFn);

    const seen: api.ChatEvent[] = [];
    await api.streamChat(7, "a cube", (e) => seen.push(e));

    const [url, init] = fetchFn.mock.calls[0];
    expect(url).toMatch(/\/projects\/7\/chat$/);
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body)).toEqual({
      message: "a cube",
      images: [],
      forge: false,
      assembly: false,
    });
    expect(seen.map((e) => e.event)).toEqual(["turn_start", "text_delta", "turn_end"]);
  });

  it("sends forge:true when the turn opts into forge mode", async () => {
    const fetchFn = vi.fn().mockResolvedValue(
      sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']),
    );
    vi.stubGlobal("fetch", fetchFn);

    await api.streamChat(7, "a cube", () => {}, undefined, true);

    const init = fetchFn.mock.calls[0][1];
    expect(JSON.parse(init.body)).toEqual({
      message: "a cube",
      images: [],
      forge: true,
      assembly: false,
    });
  });

  it("sends a clarification form's answers, and none on a turn without a form", async () => {
    const fetchFn = vi.fn().mockResolvedValue(
      sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']),
    );
    vi.stubGlobal("fetch", fetchFn);
    const answers = [
      { question: "Metric or imperial?", answer: "mm" },
      { question: "Through-hole or blind?", answer: "blind" },
    ];

    await api.streamChat(7, "stainless", () => {}, undefined, false, [], true, answers);

    // A form says both toggles as a typed turn does, off as much as on: the
    // toggles on screen are the user's, and one switched off is sent as off.
    expect(JSON.parse(fetchFn.mock.calls[0][1].body)).toEqual({
      message: "stainless",
      images: [],
      forge: false,
      assembly: true,
      answers,
    });

    fetchFn.mockResolvedValue(
      sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']),
    );
    await api.streamChat(7, "a cube", () => {});
    const typed = JSON.parse(fetchFn.mock.calls[1][1].body);
    expect(typed).not.toHaveProperty("answers");
    // A typed turn says both, off as much as on.
    expect(typed).toMatchObject({ forge: false, assembly: false });
  });

  it("sends assembly:true when the turn opts into assembly output", async () => {
    const fetchFn = vi.fn().mockResolvedValue(
      sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']),
    );
    vi.stubGlobal("fetch", fetchFn);

    await api.streamChat(7, "a cube", () => {}, undefined, false, [], true);

    const init = fetchFn.mock.calls[0][1];
    // Spelled `assembly` on the wire because that is the field name `ChatRequest`
    // declares; the two opt-ins are independent, so forge stays off here.
    expect(JSON.parse(init.body)).toEqual({
      message: "a cube",
      images: [],
      forge: false,
      assembly: true,
    });
  });

  it("puts the turn's attachments in the body as `images`", async () => {
    const fetchFn = vi.fn().mockResolvedValue(
      sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']),
    );
    vi.stubGlobal("fetch", fetchFn);

    await api.streamChat(7, "like this", () => {}, undefined, false, [
      { media_type: "image/png", data: "AAAA" },
      { media_type: "image/jpeg", data: "BBBB" },
    ]);

    expect(JSON.parse(fetchFn.mock.calls[0][1].body)).toEqual({
      message: "like this",
      images: [
        { media_type: "image/png", data: "AAAA" },
        { media_type: "image/jpeg", data: "BBBB" },
      ],
      forge: false,
      assembly: false,
    });
  });

  it("sends a turn that is nothing but an attachment", async () => {
    // The server takes an empty message when a picture came with it, so the
    // client must not quietly drop the turn or the attachment on the way.
    const fetchFn = vi.fn().mockResolvedValue(
      sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']),
    );
    vi.stubGlobal("fetch", fetchFn);

    await api.streamChat(7, "", () => {}, undefined, false, [
      { media_type: "image/webp", data: "CCCC" },
    ]);

    const body = JSON.parse(fetchFn.mock.calls[0][1].body);
    expect(body.message).toBe("");
    expect(body.images).toEqual([{ media_type: "image/webp", data: "CCCC" }]);
  });

  it("posts only the two wire fields of an attachment", async () => {
    // The composer keeps a file name and a byte count on its own copies. Posting
    // them would send the user's filenames along with a body already carrying
    // megabytes of base64.
    const fetchFn = vi.fn().mockResolvedValue(
      sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']),
    );
    vi.stubGlobal("fetch", fetchFn);

    // Bound first so it goes in as the composer's wider shape rather than as a
    // fresh literal, which TypeScript would reject before the call was made.
    const fromComposer = {
      media_type: "image/png",
      data: "AAAA",
      name: "secret-project.png",
      bytes: 3,
    };
    await api.streamChat(7, "a cube", () => {}, undefined, false, [fromComposer]);

    const [image] = JSON.parse(fetchFn.mock.calls[0][1].body).images;
    expect(Object.keys(image).sort()).toEqual(["data", "media_type"]);
  });

  it("builds an attachment URL from the project, message and image index", () => {
    // `index` counts the message's images, so the second picture of a turn is 1
    // however many text blocks sit between them.
    expect(api.attachmentUrl(7, 42, 1)).toMatch(/\/projects\/7\/messages\/42\/attachments\/1$/);
  });

  it("mirrors the server's attachment limits", () => {
    // A client-side copy of a server limit that drifts is worse than none: it
    // refuses turns the server would take, or waves through ones it will not.
    expect(api.IMAGE_LIMITS.maxBytes).toBe(3_750_000);
    expect(api.IMAGE_LIMITS.maxTurnBytes).toBe(7_500_000);
    expect(api.IMAGE_LIMITS.maxCount).toBe(4);
    expect(api.IMAGE_LIMITS.mediaTypes).toEqual([
      "image/png",
      "image/jpeg",
      "image/gif",
      "image/webp",
    ]);
  });

  it("Stop aborts the in-flight turn via the AbortController signal", async () => {
    const controller = new AbortController();
    const fetchFn = vi.fn().mockImplementation((_url: string, init: RequestInit) => {
      const signal = init.signal!;
      return new Promise((_resolve, reject) => {
        signal.addEventListener("abort", () =>
          reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
        );
      });
    });
    vi.stubGlobal("fetch", fetchFn);

    const promise = api.streamChat(7, "a cube", () => {}, controller.signal);
    controller.abort();
    await expect(promise).resolves.toBeUndefined();
    expect(fetchFn.mock.calls[0][1].signal).toBe(controller.signal);
  });

  it("carries the server's sentence when a turn is refused before it streams", async () => {
    // HTTP/2 has no reason phrase, so `statusText` is empty on a hosted
    // refusal: the sentence the server wrote is only in the body.
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Add a model key to chat." }), {
          status: 402,
          statusText: "",
        }),
      ),
    );
    await expect(api.streamChat(7, "a cube", () => {})).rejects.toMatchObject({
      name: "ApiError",
      status: 402,
      message: "Add a model key to chat.",
    });
  });

  it("falls back to the reason phrase when the body is not JSON", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("<html></html>", { status: 402, statusText: "Payment Required" })),
    );
    await expect(api.streamChat(7, "a cube", () => {})).rejects.toMatchObject({
      status: 402,
      message: "Payment Required",
    });
  });

  it("names the status when the detail is empty and there is no reason phrase", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "" }), { status: 402, statusText: "" }),
      ),
    );
    const err = await api.streamChat(7, "a cube", () => {}).catch((e: unknown) => e);
    expect((err as Error).message).toContain("402");
  });

  it("ends quietly when Stop lands while a refusal's body is being read", async () => {
    // Reading the body awaits; a Stop pressed meanwhile is a stopped turn, not
    // an error turn.
    const controller = new AbortController();
    const body = new ReadableStream({
      start(c) {
        controller.signal.addEventListener("abort", () => c.error(new DOMException("aborted", "AbortError")));
      },
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(body, { status: 402, statusText: "" })));
    const turn = api.streamChat(7, "a cube", () => {}, controller.signal);
    await new Promise((resolve) => setTimeout(resolve, 0));
    controller.abort();
    await expect(turn).resolves.toBeUndefined();
  });

  it("names the status when a refusal carries no sentence", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(new Response("<html>bad gateway</html>", { status: 502, statusText: "" })),
    );
    const err = await api.streamChat(7, "a cube", () => {}).catch((e: unknown) => e);
    expect(err).toMatchObject({ name: "ApiError", status: 502 });
    expect((err as Error).message).toContain("502");
  });
});

describe("contributed request headers", () => {
  const withdrawals: (() => void)[] = [];

  function contribute(headers: Record<string, string>) {
    withdrawals.push(registerRequestHeaders(() => headers));
  }

  afterEach(() => {
    while (withdrawals.length) withdrawals.pop()?.();
    vi.unstubAllGlobals();
  });

  it("puts a contributed header on the app's own calls", async () => {
    // `req` is what every named endpoint below it goes through, so covering it
    // here covers all of them.
    contribute({ "X-Example": "one" });
    const fetchFn = mockFetch(200, []);

    await api.listProjects();

    expect(fetchFn.mock.calls[0][1].headers.get("x-example")).toBe("one");
  });

  it("keeps the JSON default beside a contributed header", async () => {
    contribute({ "X-Example": "one" });
    const fetchFn = mockFetch(200, []);

    await api.listProjects();

    expect(fetchFn.mock.calls[0][1].headers.get("content-type")).toBe("application/json");
  });

  it("lets the call's own header win the name it shares", async () => {
    // The order that keeps `importCatalog` working: a call that spelled a
    // header out meant that one, and a contributor must not be able to take a
    // route's content type away from it.
    // Contributed in the other case on purpose: an object merged by key keeps
    // both `content-type` and `Content-Type`, and the two values then reach the
    // server comma-joined under one name — which is a 422 rather than a
    // preference. The override has to answer to the name, not to the spelling.
    contribute({ "content-type": "application/json" });
    const fetchFn = mockFetch(202, SETTLED_IMPORT);
    const file = new File([new Uint8Array([80, 75, 3, 4])], "l-bracket.cls");

    await api.importCatalog(file, "a".repeat(64));

    const headers = fetchFn.mock.calls[0][1].headers;
    expect(headers.get("content-type")).toBe("application/octet-stream");
    // And once. `Headers` joins repeats with a comma, so a surviving second
    // value shows up here rather than being invisible behind the first.
    expect(headers.get("content-type")).not.toContain(",");
  });

  it("puts a contributed header on the chat turn, which does not go through req", async () => {
    contribute({ "X-Example": "one" });
    const fetchFn = vi
      .fn()
      .mockResolvedValue(sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']));
    vi.stubGlobal("fetch", fetchFn);

    await api.streamChat(7, "a cube", () => {});

    const headers = fetchFn.mock.calls[0][1].headers;
    expect(headers.get("x-example")).toBe("one");
    expect(headers.get("content-type")).toBe("application/json");
  });

  it("keeps the chat turn's content type when a contributor spells it differently", async () => {
    // The turn passes no `init` of its own to reassert from, so it supplies its
    // content type as the call's own. Without that it would take a
    // contributor's and post a JSON body the server refuses to parse.
    contribute({ "content-type": "text/plain" });
    const fetchFn = vi
      .fn()
      .mockResolvedValue(sseResponse(['data: {"event":"turn_end","stop_reason":"end_turn"}\n\n']));
    vi.stubGlobal("fetch", fetchFn);

    await api.streamChat(7, "a cube", () => {});

    expect(fetchFn.mock.calls[0][1].headers.get("content-type")).toBe("application/json");
  });

  it("lets one contributor override another that spelled the name differently", async () => {
    // Both would otherwise survive a key merge and go out comma-joined, which
    // on a credential header means two keys on one request.
    contribute({ "X-Model-Key": "first" });
    contribute({ "x-model-key": "second" });
    const fetchFn = mockFetch(200, []);

    await api.listProjects();

    expect(fetchFn.mock.calls[0][1].headers.get("x-model-key")).toBe("second");
  });

  it("normalises a caller's Headers and a caller's array of pairs", async () => {
    // Both are legal `HeadersInit` and both arrive through the published
    // `request` export. Read with `Object.entries` they come back empty and a
    // caller's headers vanish with no error.
    contribute({ "X-Example": "contributed" });
    const fetchFn = mockFetch(200, []);

    await api.request("/projects", { headers: new Headers({ "X-Example": "from-headers" }) });
    expect(fetchFn.mock.calls[0][1].headers.get("x-example")).toBe("from-headers");

    await api.request("/projects", {
      headers: [
        ["X-Example", "a"],
        ["X-Example", "b"],
      ],
    });
    expect(fetchFn.mock.calls[1][1].headers.get("x-example")).toBe("a, b");
  });

  it("refuses a path that would send the request somewhere else", async () => {
    // A contributed credential rides every call, so an unrooted path is not a
    // typo — it is that credential leaving this origin.
    //
    // This build's `API_BASE` is absolute (`vite.config.ts` defaults it to
    // `http://localhost:8000`), so a path is refused here by failing to resolve
    // under that origin at all. The build where the guard has real work to do
    // is the same-origin one, and it is measured in `api.sameOrigin.test.ts`
    // rather than here, because `API_BASE` is settled per file.
    contribute({ "X-Model-Key": "a-secret-value" });
    const fetchFn = mockFetch(200, []);

    for (const path of ["https://elsewhere.example/x", "projects", ""]) {
      await expect(api.request(path)).rejects.toThrow("rooted at the API base");
    }

    expect(fetchFn).not.toHaveBeenCalled();
  });

  it("keeps a caller's own header value out of the refusal it throws", async () => {
    // `request` is published, so the value that trips the runtime need not be a
    // contributed one — a plugin passing its own key with a stray newline is
    // the same credential on the same screen. Handing the caller's headers to
    // `new Headers(...)` validated them all at once and raised the runtime's
    // message, which nothing on this side was holding.
    //
    // Asserted on the message this build writes rather than on the absence of
    // the secret from whatever was thrown: jsdom's own refusal quotes nothing,
    // so "does not contain the key" passes here with the guard removed. That is
    // measured, not supposed — a review round shipped exactly that assertion.
    // The redaction itself is measured against a quoting runtime in
    // `headers.test.ts`; what this one holds is that the caller's headers go
    // through the guard at all.
    const fetchFn = mockFetch(200, []);

    await expect(
      api.request("/projects", { headers: { Authorization: "Bearer sk-live-SECRETVALUE\r\nX: 1" } }),
    ).rejects.toThrow("a request header is not valid: Authorization");

    expect(fetchFn).not.toHaveBeenCalled();
  });

  it("keeps the caller's path out of the refusal it throws", async () => {
    // `errMessage` renders `Error.message` straight into a toast, so a message
    // that interpolated the path would put whatever the caller passed on the
    // screen — and a caller that got the path wrong is the one most likely to
    // have built it out of something that should not be read aloud.
    contribute({ "X-Model-Key": "a-secret-value" });
    mockFetch(200, []);

    await expect(api.request("https://elsewhere.example/x?token=a-secret-value")).rejects.toThrow(
      expect.objectContaining({ message: expect.not.stringContaining("a-secret-value") }),
    );
  });

  it("never smuggles a contributed header into a stream URL", async () => {
    // `EventSource` carries no custom header, and the reachable-looking way to
    // work around that is to put the value in the query string — where it lands
    // in every access log between here and the server.
    //
    // This one cannot fail against the code as it stands: `openStream` reads no
    // header state at all. It is here as a guard against the edit that adds it,
    // not as a check on the merge below.
    contribute({ "X-Example": "a-secret-value" });
    const captured: { url: string }[] = [];
    class FakeES {
      onmessage: ((e: { data: string }) => void) | null = null;
      onerror: ((e: Event) => void) | null = null;
      close = vi.fn();
      constructor(public url: string) {
        captured.push(this);
      }
    }
    vi.stubGlobal("EventSource", FakeES as unknown as typeof EventSource);

    api.streamGenerate(2, "a rod", () => {});

    expect(captured[0].url).not.toContain("a-secret-value");
    expect(captured[0].url).not.toContain("X-Example");
  });

  it("stops sending a header once its source is withdrawn", async () => {
    const withdraw = registerRequestHeaders(() => ({ "X-Example": "one" }));
    withdraw();
    const fetchFn = mockFetch(200, []);

    await api.listProjects();

    expect(fetchFn.mock.calls[0][1].headers.get("x-example")).toBeNull();
  });
});

describe("a change to a tree that outlasts its request", () => {
  const DONE = { ok: true, error: null, version: { id: 9 } };

  it("rerunVersion returns the route's body where the re-run was answered at once", async () => {
    const fetchFn = answerInTurn([200, DONE]);
    const pending = vi.fn();

    const out = await api.rerunVersion(4, { pollMs: 0, onPending: pending });

    expect(out.version.id).toBe(9);
    expect(fetchFn).toHaveBeenCalledTimes(1);
    expect(pending).not.toHaveBeenCalled();
  });

  it("rerunVersion reads a 202's job to its end and returns the body it settles on", async () => {
    // Taken for the answer, the 202 would read as a re-run made: the versions
    // would be loaded again with nothing new among them.
    const fetchFn = answerInTurn(
      [202, { id: "job/1", state: "pending" }],
      [200, { id: "job/1", state: "pending" }],
      [200, { id: "job/1", state: "done", result: DONE }],
    );
    const pending = vi.fn();

    const out = await api.rerunVersion(4, { pollMs: 0, onPending: pending });

    expect(out).toEqual(DONE);
    expect(fetchFn).toHaveBeenCalledTimes(3);
    expect(fetchFn.mock.calls[1][0]).toMatch(/\/versions\/jobs\/job%2F1$/);
    expect(pending).toHaveBeenCalledTimes(1);
  });

  it("a job's refusal is thrown as the route's own, with when to ask again", async () => {
    answerInTurn(
      [202, { id: "job-1", state: "pending" }],
      [200, { id: "job-1", state: "refused", status: 503, detail: "busy reading", retry_after: 5 }],
    );

    const err = await api.rerunVersion(4, { pollMs: 0 }).catch((e) => e);

    expect(err).toMatchObject({ name: "ApiError", status: 503, message: "busy reading", retryAfter: 5 });
  });

  it("a busy answer to the request itself carries when to ask again", async () => {
    answerInTurn([503, { detail: "as many changes as it will" }, { "Retry-After": "5" }]);

    const err = await api.rerunVersion(4).catch((e) => e);

    expect(err).toMatchObject({ name: "ApiError", status: 503, retryAfter: 5 });
  });

  it("a job whose reading ends without an answer is lost, not failed", async () => {
    answerInTurn([202, { id: "job-1", state: "pending" }], [500, { detail: "broke" }]);

    const err = await api.rerunVersion(4, { pollMs: 0 }).catch((e) => e);

    expect(err).toBeInstanceOf(api.ChangeLost);
    expect(err.message).toMatch(/may still be written/);
  });

  it("a job the server no longer has ends the reading as a 404", async () => {
    answerInTurn([202, { id: "job-1", state: "pending" }], [404, { detail: "no change by that id" }]);

    const err = await api.rerunVersion(4, { pollMs: 0 }).catch((e) => e);

    expect(err).toMatchObject({ name: "ApiError", status: 404 });
  });
});
