/** Viewport UI state + an imperative command bus for the r3f camera.
 *
 * The toolbar/ViewCube mutate this store; an in-Canvas CameraRig subscribes and
 * applies camera moves. One-shot actions (view/fit/reset) are dispatched as a
 * command with a monotonically increasing nonce so the rig reacts exactly once.
 * Display-mode/appearance state and inspection extend this. */
import { useSyncExternalStore } from "react";

import { nextJoint } from "./assemblyMotion";
import type { ViewName } from "./math";
import type { PublishedPartTree } from "./partTree";

export type Projection = "perspective" | "orthographic";
export type DisplayMode = "shaded" | "wireframe" | "xray";
export type Tool = "none" | "measure" | "section";
export type Axis = "x" | "y" | "z";
export type Point3 = [number, number, number];
export type AssemblyPlay = "apart" | "together";

export interface ViewCommand {
  kind: "view" | "fit" | "reset";
  view?: ViewName;
  nonce: number;
}

/** Something in the viewer that is not this machine's work.
 *
 * A catalogue held somewhere else is looked at before it is fetched, so the
 * viewer has to draw a mesh belonging to no project here. `url` is null when
 * there is nothing to draw and `note` says why: a viewer that simply goes blank
 * reads as a broken one, and the reason is what tells the two apart. */
export interface Preview {
  url: string | null;
  title: string;
  note?: string | null;
}

export interface ViewportState {
  projection: Projection;
  displayMode: DisplayMode;
  opacity: number;
  gridVisible: boolean;
  axesVisible: boolean;
  command: ViewCommand | null;
  /** What is being looked at in place of the active version, when anything is.
   * Null is the ordinary case, and means the viewer is following this machine. */
  preview: Preview | null;
  // inspection
  tool: Tool;
  sectionAxis: Axis;
  sectionOffset: number; // -1..1 across the bbox extent
  measurePoints: Point3[];
  triangleCount: number | null;
  // assembly play
  assemblySteps: number; // steps the model on screen comes apart in; 0 hides the control
  assemblyPosition: number; // 0 assembled … assemblySteps all out; a fraction is a step under way
  assemblyPlay: AssemblyPlay | null; // which way the parts move on their own; null when still
  /** The chapters the motion on screen plays, by name and count; none for a flat one. */
  assemblyChapters: readonly { name: string; count: number }[];
  /** Which of them is chosen, by place; the last is the whole. */
  assemblyChapter: number;
  /** The parts the chosen chapter shows, every other one not drawn; null for all. */
  chapterParts: readonly number[] | null;
  // parts, by the ordinal their files are numbered by
  hiddenParts: number[]; // not drawn
  highlightedParts: readonly number[]; // picked out from the part list: one part, or a group's
  selectedPart: number | null; // picked in the viewport, until another is or a click lands on nothing
  partTree: PublishedPartTree | null; // the parts as the mounted whole-assembly file groups them; null for a flat list
  /** What is selected in an instanced scene: the nodes from the root's first
   * member down to it, by their place in the scene's node list; null for none. */
  selectedPath: readonly number[] | null;
  /** Counts each change to what the model is drawn from after it was mounted:
   * whatever applies itself to the model's meshes applies itself again. */
  modelRevision: number;
  /** Whether what is drawn still stands in for the model, its meshes on their
   * way: a picture or a count taken now would be of the stand-ins. */
  modelPending: boolean;
}

/** No parts: one list, so an unchanged "none" never reads as a change. */
const NONE: readonly number[] = [];

const initial: ViewportState = {
  projection: "perspective",
  displayMode: "shaded",
  opacity: 1,
  gridVisible: true,
  axesVisible: true,
  command: null,
  preview: null,
  tool: "none",
  sectionAxis: "z",
  sectionOffset: 0,
  measurePoints: [],
  triangleCount: null,
  assemblySteps: 0,
  assemblyPosition: 0,
  assemblyPlay: null,
  assemblyChapters: [],
  assemblyChapter: 0,
  chapterParts: null,
  hiddenParts: [],
  highlightedParts: NONE,
  selectedPart: null,
  partTree: null,
  selectedPath: null,
  modelRevision: 0,
  modelPending: false,
};

type Listener = () => void;

export class ViewportStore {
  private state: ViewportState = { ...initial };
  private listeners = new Set<Listener>();
  private nonce = 0;

  get = (): ViewportState => this.state;

  subscribe = (fn: Listener): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  private set(patch: Partial<ViewportState>) {
    this.state = { ...this.state, ...patch };
    this.listeners.forEach((l) => l());
  }

  setProjection(projection: Projection) {
    this.set({ projection });
  }
  toggleProjection() {
    this.setProjection(this.state.projection === "perspective" ? "orthographic" : "perspective");
  }
  setDisplayMode(displayMode: DisplayMode) {
    this.set({ displayMode });
  }
  setOpacity(opacity: number) {
    this.set({ opacity });
  }
  setGridVisible(gridVisible: boolean) {
    this.set({ gridVisible });
  }
  setAxesVisible(axesVisible: boolean) {
    this.set({ axesVisible });
  }

  setTool(tool: Tool) {
    // leaving measure clears its annotations
    const patch: Partial<ViewportState> = {
      tool,
      measurePoints: tool === "measure" ? this.state.measurePoints : [],
    };
    // Measure and section read the model as it is assembled — a section box
    // around parts that are apart, or a distance between two of them, is a
    // reading of a shape that does not exist — so choosing either brings the
    // parts home first.
    if (tool !== "none") Object.assign(patch, { assemblyPosition: 0, assemblyPlay: null });
    this.set(patch);
  }
  setSectionAxis(sectionAxis: Axis) {
    this.set({ sectionAxis });
  }
  setSectionOffset(sectionOffset: number) {
    this.set({ sectionOffset });
  }
  addMeasurePoint(p: Point3) {
    // cap at 3 points (segment + angle); a 4th starts a fresh measurement
    const pts = this.state.measurePoints.length >= 3 ? [] : this.state.measurePoints;
    this.set({ measurePoints: [...pts, p] });
  }
  clearMeasure() {
    this.set({ measurePoints: [] });
  }
  setTriangleCount(triangleCount: number | null) {
    this.set({ triangleCount });
  }

  // Always starts assembled and still, because the steps belong to the model
  // just drawn: a position carried over from the last one would put this one's
  // parts somewhere nobody moved them.
  setAssemblySteps(assemblySteps: number) {
    this.set({ assemblySteps, assemblyPosition: 0, assemblyPlay: null });
  }
  // Moving the parts off assembled leaves measure or section for orbit, for the
  // same reason choosing either brings them home: neither can read parts that
  // are apart. It does not stop play, so playing can move the parts through it.
  setAssemblyPosition(position: number) {
    this.set(this.positionPatch(position));
  }
  // A step stops play there, because a step is a place to look at.
  stepAssembly(dir: 1 | -1) {
    this.set({
      ...this.positionPatch(nextJoint(this.state.assemblyPosition, dir)),
      assemblyPlay: null,
    });
  }
  private positionPatch(position: number): Partial<ViewportState> {
    const assemblyPosition = Math.min(Math.max(position, 0), this.state.assemblySteps);
    return assemblyPosition > 0 && this.state.tool !== "none"
      ? { assemblyPosition, tool: "none", measurePoints: [] }
      : { assemblyPosition };
  }
  /** The chapters the motion on screen plays; the whole, the last, is chosen. */
  setAssemblyChapters(chapters: readonly { name: string; count: number }[]) {
    this.set({ assemblyChapters: chapters, assemblyChapter: Math.max(chapters.length - 1, 0) });
  }
  /** Choose a chapter to play, assembled and still, as a new model would start. */
  chooseAssemblyChapter(chapter: number) {
    this.set({ assemblyChapter: chapter, assemblyPosition: 0, assemblyPlay: null });
  }
  setChapterParts(chapterParts: readonly number[] | null) {
    this.set({ chapterParts });
  }
  playAssembly(assemblyPlay: AssemblyPlay) {
    this.set({ assemblyPlay });
  }
  stopAssembly() {
    this.set({ assemblyPlay: null });
  }

  /** Hide every part of `parts`, or show every one: a group's row acts on all below it. */
  setPartsHidden(parts: readonly number[], hidden: boolean) {
    const rest = this.state.hiddenParts.filter((p) => !parts.includes(p));
    this.set({ hiddenParts: hidden ? [...rest, ...parts] : rest });
  }
  showAllParts() {
    if (this.state.hiddenParts.length) this.set({ hiddenParts: [] });
  }
  highlightPart(part: number | null) {
    this.highlightParts(part === null ? NONE : [part]);
  }
  // Only on a change: the part list sets this on every pointer movement in and
  // out of a row, and each set wakes every subscriber.
  highlightParts(parts: readonly number[]) {
    const now = this.state.highlightedParts;
    if (now.length === parts.length && now.every((p, i) => p === parts[i])) return;
    this.set({ highlightedParts: parts.length ? [...parts] : NONE });
  }
  // A part chosen by ordinal is no scene node chosen: the two never disagree.
  selectPart(part: number | null) {
    if (this.state.selectedPart !== part || this.state.selectedPath !== null) {
      this.set({ selectedPart: part, selectedPath: null });
    }
  }
  /** Select the scene node at the end of `path`, and the part it is where it is
   * one: a group selected is no one part. */
  selectPath(path: readonly number[] | null, part: number | null) {
    const same =
      this.state.selectedPath === path ||
      (path !== null &&
        this.state.selectedPath !== null &&
        path.length === this.state.selectedPath.length &&
        path.every((node, i) => this.state.selectedPath![i] === node));
    if (same && this.state.selectedPart === part) return;
    this.set({ selectedPath: path, selectedPart: part });
  }
  /** Say that what the model is drawn from has changed, and whether it still
   * stands in for the model. */
  modelChanged(pending: boolean) {
    this.set({ modelRevision: this.state.modelRevision + 1, modelPending: pending });
  }
  setPartTree(partTree: PublishedPartTree | null) {
    if (this.state.partTree !== partTree) this.set({ partTree });
  }
  /** Forget what was hidden, picked out and selected. Each names parts by
   * ordinal, and the same ordinal on another model is another part. */
  resetParts() {
    const { hiddenParts, highlightedParts, selectedPart, selectedPath } = this.state;
    if (hiddenParts.length || highlightedParts.length || selectedPart !== null || selectedPath !== null) {
      this.set({ hiddenParts: [], highlightedParts: NONE, selectedPart: null, selectedPath: null });
    }
  }

  showPreview(preview: Preview) {
    this.set({ preview });
  }
  /** Stop looking at something that is not here.
   *
   * Guarded rather than unconditional: every return to this machine's own work
   * calls it — opening a project, picking a version, a generation finishing —
   * and most of those times there was no preview to end. Setting anyway would
   * wake every subscriber to say nothing changed. */
  clearPreview() {
    if (this.state.preview) this.set({ preview: null });
  }

  private dispatch(kind: ViewCommand["kind"], view?: ViewName) {
    this.set({ command: { kind, view, nonce: ++this.nonce } });
  }
  view(name: ViewName) {
    this.dispatch("view", name);
  }
  fit() {
    this.dispatch("fit");
  }
  reset() {
    this.dispatch("reset");
  }
}

/** Process-wide viewport store (the Canvas + its toolbar share one instance). */
export const viewportStore = new ViewportStore();

export function useViewport<T>(selector: (s: ViewportState) => T): T {
  return useSyncExternalStore(
    viewportStore.subscribe,
    () => selector(viewportStore.get()),
  );
}

/** What a panel shipped outside this tree is given, in place of the store.
 *
 * `plugin.ts` withholds `viewportStore` and says why: a panel that wants to show
 * a model this machine does not hold yet should reach for a capability the
 * engine offers, not a handle it steers. These three are that capability, and
 * they are the whole of it — start showing something, stop showing it, and know
 * whether something is being shown. Anything more would freeze the viewport's
 * internals as public API, which is far more than the feature needs.
 *
 * Bound here rather than re-exported off the class: a method handed over
 * detached would set state on `undefined`, and it would do it silently until the
 * first render that read the result. */
export const showPreview = (preview: Preview): void => viewportStore.showPreview(preview);
export const clearPreview = (): void => viewportStore.clearPreview();

/** Whether the viewer is showing something that is not this machine's work.
 *
 * A boolean rather than the `Preview` itself. Not because the type is private —
 * `showPreview` takes one, so its fields are public either way — but because
 * reading is the side worth keeping loose: a panel wants to know whether to draw
 * an "exit preview" control, and answering with the record would let it come to
 * depend on which fields are set when, and on what the engine puts there for
 * previews the panel did not start. The comparison belongs here. */
export function usePreviewing(): boolean {
  return useViewport((s) => s.preview?.url != null);
}
