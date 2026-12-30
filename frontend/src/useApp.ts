/** Bound app actions with toast-on-error. */
import * as actions from "./actions";
import { ApiError, ChangeLost } from "./api";
import { useToast } from "./components";
import { useStore } from "./state";

/** The two actions a panel shipped outside this tree is given.
 *
 * `plugin.ts` withholds `useApp` — a panel is rendered *inside* the app and does
 * not assemble one — but a panel that puts a catalogue item on this machine has
 * to be able to open what it just made, or the user is left holding a result
 * with nowhere to go.
 *
 * Narrowed from `useApp` rather than rebuilt beside it, so the two cannot drift.
 * That also carries `guard` across without restating it: these fail by raising a
 * toast, never by rejecting, and a panel written against a rejecting promise
 * would silently never see its catch. */
export function useProjectActions(): Pick<
  ReturnType<typeof useApp>,
  "selectProject" | "cloneCatalogItem"
> {
  const { selectProject, cloneCatalogItem } = useApp();
  return { selectProject, cloneCatalogItem };
}

/** Re-run a version, saying what a long one and a refused one are.
 *
 * A re-run of a kit's tree outlasts its request: it is said to be still going
 * when that happens, and done when it is, since nothing else on the page moves
 * for minutes. A busy machine's refusal says when to ask again, and a re-run
 * this lost track of is not told as a failure: it may still be written. */
async function rerunVersion(
  store: ReturnType<typeof useStore>,
  toast: ReturnType<typeof useToast>,
  id: number,
): Promise<void> {
  let followed = false;
  try {
    await actions.rerunVersion(store, id, () => {
      followed = true;
      toast.toast({
        title: `Still re-running v${id}`,
        description: "This model takes a while to rebuild. It goes on if you leave this page.",
      });
    });
    if (followed) toast.success(`Re-ran v${id}`);
  } catch (err) {
    if (err instanceof ChangeLost) toast.error("Lost track of this re-run", err.message);
    else if (err instanceof ApiError && err.status === 503) {
      toast.error("This machine is busy", busySentence(err));
    } else toast.error("Action failed", err instanceof Error ? err.message : String(err));
  }
}

/** What a busy answer says, with when to ask again where it said so. */
export function busySentence(err: ApiError): string {
  if (!err.retryAfter) return err.message;
  const secs = Math.ceil(err.retryAfter);
  return `${err.message} Try again in ${secs} second${secs === 1 ? "" : "s"}.`;
}

export function useApp() {
  const store = useStore();
  const toast = useToast();

  // What an action returns is passed on; one that failed returns undefined.
  function guard<A extends unknown[], R>(fn: (...a: A) => Promise<R> | R) {
    return async (...args: A): Promise<R | undefined> => {
      try {
        return await fn(...args);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        toast.error("Action failed", msg);
        return undefined;
      }
    };
  }

  return {
    store,
    createProject: guard((name: string) => actions.createProject(store, name)),
    renameProject: guard((id: number, name: string) => actions.renameProject(store, id, name)),
    removeProject: guard((id: number) => actions.removeProject(store, id)),
    selectProject: guard((id: number) => actions.selectProject(store, id)),
    rerunVersion: (id: number) => rerunVersion(store, toast, id),
    branchFrom: guard((versionId: number) => actions.branchFrom(store, versionId)),
    cloneCatalogItem: guard((projectId: number, name?: string) =>
      actions.cloneCatalogItem(store, projectId, name),
    ),
    removeCatalogItem: guard((houseId: string, projectId: number) =>
      actions.removeCatalogItem(store, houseId, projectId),
    ),
    reparametrize: guard((versionId: number, params: Record<string, import("./api").ParamValue>) =>
      actions.reparametrize(store, versionId, params),
    ),
    showVersion: guard((id: number) => actions.showVersion(store, id)),
    recallPrompt: (text: string) => store.set({ recalledPrompt: text }),
    clearRecalled: () => store.set({ recalledPrompt: null }),
    generate: (prompt: string) => actions.generate(store, prompt),
    refine: (priorVersionId: number, delta: string) => actions.refine(store, priorVersionId, delta),
    chat: (
      message: string,
      forge?: boolean,
      images?: import("./api").ImageAttachment[],
      assembly?: boolean,
      answers?: import("./api").ClarificationAnswer[],
      shown?: string,
    ) => actions.chat(store, message, forge, images, assembly, answers, shown),
    stopChat: () => actions.stopChat(store),
    steerChat: guard((message: string) => actions.steerChat(store, message)),
    bootstrap: guard(() => actions.bootstrap(store)),
    openShared: guard((projectId: number, versionId?: number) =>
      actions.openShared(store, projectId, versionId),
    ),
  };
}
