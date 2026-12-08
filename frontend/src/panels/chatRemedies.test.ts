import { afterEach, describe, expect, it } from "vitest";

import { registerChatRemedy, remedyFor, unregisterChatRemedy } from "./chatRemedies";
import { registerPanel, unregisterPanel } from "./registry";

const PANEL = "test-model-key";

function withPanel() {
  registerPanel(PANEL, { label: "Model key", icon: null, render: () => null });
}

afterEach(() => {
  unregisterChatRemedy(402);
  unregisterPanel(PANEL);
});

describe("chat remedies", () => {
  it("offers the remedy registered for a refusal's status, and only for that status", () => {
    withPanel();
    registerChatRemedy(402, { label: "Add a model key", panel: PANEL });
    expect(remedyFor(402)).toEqual({ label: "Add a model key", panel: PANEL });
    expect(remedyFor(429)).toBeUndefined();
  });

  it("offers nothing when the panel it names is not in this build", () => {
    // A button that opened an empty flyout would be worse than none.
    registerChatRemedy(402, { label: "Add a model key", panel: PANEL });
    expect(remedyFor(402)).toBeUndefined();
  });

  it("takes a remedy back when its handle is called", () => {
    withPanel();
    const withdraw = registerChatRemedy(402, { label: "Add a model key", panel: PANEL });
    withdraw();
    expect(remedyFor(402)).toBeUndefined();
  });

  it("withdraws the remedy for a status", () => {
    withPanel();
    registerChatRemedy(402, { label: "Add a model key", panel: PANEL });
    unregisterChatRemedy(402);
    expect(remedyFor(402)).toBeUndefined();
  });

  it("leaves a later registration in place when a stale handle is called", () => {
    withPanel();
    const remedy = { label: "Add a model key", panel: PANEL };
    const stale = registerChatRemedy(402, remedy);
    // The same object again: the handle must tell registrations apart, not objects.
    registerChatRemedy(402, remedy);
    stale();
    expect(remedyFor(402)).toEqual(remedy);
  });
});
