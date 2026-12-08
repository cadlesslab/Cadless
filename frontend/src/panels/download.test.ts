import { afterEach, describe, expect, it, vi } from "vitest";

import { fetchAndSave, fetchGcode } from "./download";

const SENTENCE = "This version has not been sliced yet.";

function refusing() {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ detail: SENTENCE }), { status: 409, statusText: "Conflict" }),
    ),
  );
}

afterEach(() => vi.unstubAllGlobals());

describe("a refused download", () => {
  it("carries the server's sentence when a file is saved", async () => {
    refusing();
    await expect(fetchAndSave("/x", "x.gcode")).rejects.toMatchObject({ status: 409, message: SENTENCE });
  });

  it("carries the server's sentence when G-code is read for USB", async () => {
    refusing();
    await expect(fetchGcode("/x")).rejects.toMatchObject({ status: 409, message: SENTENCE });
  });
});
