/** Slim viewport overlay: opacity + inspection tools (Orbit/Measure/Section)
 * and their sub-controls, and the assembly controls when the model has a
 * motion to play. Named views, fit/reset, projection,
 * display mode and grid/axes now live in the workspace Toolbar / View menu;
 * this overlay stays on the canvas next to the ViewCube for in-context tools. */
import { Button, SegmentedControl, Slider } from "../components";
import { useViewport, viewportStore } from "./viewportStore";

/** How finely the assembly slider moves: fine enough to stop a part anywhere
 * along its joint, not only at its ends. */
const SCRUB_STEP = 0.01;

export function ViewportToolbar() {
  const opacity = useViewport((s) => s.opacity);
  const tool = useViewport((s) => s.tool);
  const sectionAxis = useViewport((s) => s.sectionAxis);
  const sectionOffset = useViewport((s) => s.sectionOffset);
  const assemblySteps = useViewport((s) => s.assemblySteps);
  const assemblyPosition = useViewport((s) => s.assemblyPosition);

  return (
    <div className="vp-toolbar" role="toolbar" aria-label="Viewport controls">
      <div className="vp-group vp-opacity" aria-label="Opacity">
        <span className="vp-label">Opacity</span>
        <Slider
          label="Opacity"
          min={0.1}
          max={1}
          step={0.05}
          value={opacity}
          onValueChange={(v) => viewportStore.setOpacity(v)}
        />
      </div>

      <SegmentedControl
        ariaLabel="Inspection tool"
        value={tool}
        onChange={(v) => viewportStore.setTool(v)}
        segments={[
          { value: "none", label: "Orbit" },
          { value: "measure", label: "Measure" },
          { value: "section", label: "Section" },
        ]}
      />

      {tool === "section" && (
        <div className="vp-group vp-section" aria-label="Section controls">
          <SegmentedControl
            ariaLabel="Section axis"
            value={sectionAxis}
            onChange={(v) => viewportStore.setSectionAxis(v)}
            segments={[
              { value: "x", label: "X" },
              { value: "y", label: "Y" },
              { value: "z", label: "Z" },
            ]}
          />
          <Slider
            label="Section offset"
            min={-1}
            max={1}
            step={0.02}
            value={sectionOffset}
            onValueChange={(v) => viewportStore.setSectionOffset(v)}
          />
        </div>
      )}

      {tool === "measure" && (
        <div className="vp-group" aria-label="Measure controls">
          <span className="vp-label">Click points to measure</span>
          <Button size="sm" variant="ghost" onClick={() => viewportStore.clearMeasure()}>
            Clear
          </Button>
        </div>
      )}

      {assemblySteps > 0 && <AssemblyChapters />}
      {assemblySteps > 0 && (
        <AssemblyControls steps={assemblySteps} position={assemblyPosition} />
      )}
    </div>
  );
}

/** The longest chapter name shown whole; a longer one is cut with an ellipsis. */
const CHAPTER_NAME_SHOWN = 24;

/** What a chapter's button says: "wheel × 4" for a sub-assembly placed four
 * times, "Whole car" for the last, its name cut to fit the toolbar. */
export function chapterLabel(chapter: { name: string; count: number }, whole: boolean): string {
  const name =
    chapter.name.length > CHAPTER_NAME_SHOWN
      ? `${chapter.name.slice(0, CHAPTER_NAME_SHOWN - 1)}…`
      : chapter.name;
  if (whole) return `Whole ${name}`;
  return chapter.count > 1 ? `${name} × ${chapter.count}` : name;
}

/** The chapters of a motion that has them: each distinct sub-assembly, built once
 * ("Wheel × 4"), then the whole. Choosing one plays it alone, its parts the
 * only ones drawn: how deep the model is taken apart. */
function AssemblyChapters() {
  const chapters = useViewport((s) => s.assemblyChapters);
  const chosen = useViewport((s) => s.assemblyChapter);
  if (chapters.length === 0) return null;
  return (
    <div className="vp-group vp-chapters" role="group" aria-label="Chapters">
      {chapters.map((chapter, n) => (
        <Button
          key={n}
          size="sm"
          variant={n === chosen ? "primary" : "ghost"}
          aria-pressed={n === chosen}
          onClick={() => viewportStore.chooseAssemblyChapter(n)}
        >
          {chapterLabel(chapter, n === chapters.length - 1)}
        </Button>
      ))}
    </div>
  );
}

/** Play, step and scrub an assembly apart and back together.
 *
 * Only offered for a model that has joints to play, so a model without a
 * measured assembly looks exactly as it did. Each button is disabled where it
 * would do nothing, rather than left to be pressed for no answer. */
function AssemblyControls({ steps, position }: { steps: number; position: number }) {
  const assembled = position <= 0;
  const apart = position >= steps;
  return (
    <div className="vp-group vp-assembly" role="group" aria-label="Assembly">
      <Button
        size="sm"
        variant="ghost"
        disabled={apart}
        onClick={() => viewportStore.playAssembly("apart")}
      >
        Take apart
      </Button>
      <Button
        size="sm"
        variant="ghost"
        disabled={assembled}
        onClick={() => viewportStore.playAssembly("together")}
      >
        Put together
      </Button>
      <Button
        size="sm"
        variant="ghost"
        disabled={assembled}
        onClick={() => viewportStore.stepAssembly(-1)}
      >
        Step back
      </Button>
      <Button
        size="sm"
        variant="ghost"
        disabled={apart}
        onClick={() => viewportStore.stepAssembly(1)}
      >
        Step forward
      </Button>
      <Slider
        label="Assembly step"
        min={0}
        max={steps}
        step={SCRUB_STEP}
        value={position}
        onValueChange={(v) => {
          // A scrub is a place picked by hand; left playing, the next frame
          // would carry the parts on past it.
          viewportStore.stopAssembly();
          viewportStore.setAssemblyPosition(v);
        }}
      />
      {/* The step in motion, or the one just finished: parts on their way
          through step 2 are in step 2, not in step 1. */}
      <span className="vp-label vp-assembly-at">
        {assembled ? "Assembled" : `Step ${Math.ceil(position)} of ${steps}`}
      </span>
    </div>
  );
}
