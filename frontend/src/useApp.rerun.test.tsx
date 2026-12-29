/** What a re-run says while it is followed as a job, and when it is refused. */
import { fireEvent, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import * as api from "./api";
import { renderWithProviders } from "./test/utils";
import { useApp } from "./useApp";

vi.mock("./api", async (orig) => ({
  ...(await orig<typeof import("./api")>()),
  rerunVersion: vi.fn(),
  listVersions: vi.fn(async () => []),
}));

function Probe() {
  const app = useApp();
  return <button onClick={() => void app.rerunVersion(3)}>rerun</button>;
}

afterEach(() => vi.clearAllMocks());

describe("re-running a version", () => {
  it("says a long re-run is still going, and then that it is done", async () => {
    let finish: () => void = () => {};
    vi.mocked(api.rerunVersion).mockImplementation(async (_id, options) => {
      options?.onPending?.();
      await new Promise<void>((resolve) => (finish = resolve));
      return { ok: true, error: null, version: {} as api.Version };
    });
    renderWithProviders(<Probe />, { activeProjectId: 1 });

    fireEvent.click(screen.getByRole("button", { name: "rerun" }));

    expect(await screen.findByText("Still re-running v3")).toBeInTheDocument();
    expect(screen.queryByText("Re-ran v3")).not.toBeInTheDocument();
    finish();
    expect(await screen.findByText("Re-ran v3")).toBeInTheDocument();
    expect(api.listVersions).toHaveBeenCalledWith(1);
  });

  it("says nothing more of a re-run answered at once", async () => {
    vi.mocked(api.rerunVersion).mockResolvedValue({ ok: true, error: null, version: {} as api.Version });
    renderWithProviders(<Probe />, { activeProjectId: 1 });

    fireEvent.click(screen.getByRole("button", { name: "rerun" }));

    await vi.waitFor(() => expect(api.listVersions).toHaveBeenCalled());
    expect(screen.queryByText(/re-ran|re-running/i)).not.toBeInTheDocument();
  });

  it("tells a busy machine's refusal as busy, with when to ask again", async () => {
    vi.mocked(api.rerunVersion).mockRejectedValue(
      new api.ApiError(503, "This machine is already making as many changes as it will at once.", 5),
    );
    renderWithProviders(<Probe />, { activeProjectId: 1 });

    fireEvent.click(screen.getByRole("button", { name: "rerun" }));

    expect(await screen.findByText("This machine is busy")).toBeInTheDocument();
    expect(
      screen.getByText(
        "This machine is already making as many changes as it will at once. Try again in 5 seconds.",
      ),
    ).toBeInTheDocument();
  });

  it("does not tell a re-run it lost track of as a failure", async () => {
    vi.mocked(api.rerunVersion).mockRejectedValue(new api.ChangeLost(new TypeError("x")));
    renderWithProviders(<Probe />, { activeProjectId: 1 });

    fireEvent.click(screen.getByRole("button", { name: "rerun" }));

    expect(await screen.findByText("Lost track of this re-run")).toBeInTheDocument();
    expect(screen.queryByText("Action failed")).not.toBeInTheDocument();
  });
});
