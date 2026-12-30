import { describe, expect, it } from "vitest";

import { WINDOW_FROM, WINDOW_ROWS, rowHeight, rowWindow } from "./rowWindow";

describe("rowWindow", () => {
  it("holds every row of a list no longer than the bound", () => {
    expect(rowWindow(WINDOW_FROM, 5000, 26)).toEqual({
      windowed: false, start: 0, end: WINDOW_FROM, before: 0, after: 0,
    });
  });

  it("windows a list from one row past a hundred", () => {
    // Policy lock: a list of a hundred rows renders as it always did, and the
    // cost of rendering every row is paid from the next one up.
    expect(WINDOW_FROM).toBe(100);
    expect(rowWindow(100, 0, 26).windowed).toBe(false);
    expect(rowWindow(101, 0, 26)).toMatchObject({ windowed: true, start: 0, end: WINDOW_ROWS });
  });

  it("says a row's height once, for the stylesheet to read", () => {
    expect(rowHeight(26)).toEqual({ "--row-px": "26px" });
  });

  it("holds a fixed number of rows of a longer list, and leaves room for the rest", () => {
    const top = rowWindow(517, 0, 26);
    expect(top).toMatchObject({ windowed: true, start: 0, end: WINDOW_ROWS, before: 0 });
    expect(top.after).toBe((517 - WINDOW_ROWS) * 26);

    const middle = rowWindow(517, 200 * 26, 26);
    expect(middle.end - middle.start).toBe(WINDOW_ROWS);
    expect(middle.start).toBeLessThanOrEqual(200);
    expect(middle.end).toBeGreaterThan(200 + 20);
    // The room above, the rows held and the room below are the whole list.
    expect(middle.before + WINDOW_ROWS * 26 + middle.after).toBe(517 * 26);
  });

  it("never runs past the end, however far the box says it is scrolled", () => {
    expect(rowWindow(517, 10_000_000, 26)).toMatchObject({
      start: 517 - WINDOW_ROWS, end: 517, after: 0,
    });
  });
});
