/** react-three-fiber viewport.
 *
 * GLB load + grid/axes + orbit.: ViewCube, named-view presets,
 * fit/reset, ortho/perspective (CameraRig + ViewCommands + the overlay toolbar). */
import { Bounds, GizmoHelper, GizmoViewcube, Grid, Html } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import {
  Component,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import * as THREE from "three";

import { drawnUrl } from "../api";
import { setThumbnail } from "../panels/thumbnails";

import { useActiveVersion, useStoreSelector } from "../state";
import { AssemblyPlayer } from "./AssemblyPlayer";
import { CameraRig } from "./CameraRig";
import {
  Appearance,
  gridConfig,
  Ground,
  ModelBox,
  SceneEnvironment,
  START_CAMERA,
} from "./effects";
import { Measure, SectionPlane, TriangleCounter } from "./inspectionScene";
import { InstancedScene, type SceneView } from "./InstancedScene";
import { ModelParts } from "./ModelParts";
import { firstDrawnHitOn, pickedPart, picturesTheModel } from "./partView";
import { PreviewBanner } from "./PreviewBanner";
import { Readout } from "./Readout";
import { UnverifiedBanner } from "./UnverifiedBanner";
import { useAssemblyMotion } from "./useAssemblyMotion";
import { usePartGroups } from "./usePartGroups";
import { usePreviewSubject } from "./usePreviewSubject";
import { sceneTree } from "./scene";
import { useSceneView, viewerDrawing } from "./useSceneView";
import { FitToModel, ViewCommands } from "./ViewCommands";
import { ViewportToolbar } from "./ViewportToolbar";
import { useViewport, viewportStore } from "./viewportStore";
import type { ThreeEvent } from "@react-three/fiber";

/** Read a CSS custom property, recomputed whenever the theme changes. */
function useCssVar(name: string): string {
  const theme = useStoreSelector((s) => s.theme);
  const [value, setValue] = useState("#0f1115");
  useEffect(() => {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    if (v) setValue(v);
  }, [name, theme]);
  return value;
}

class GltfErrorBoundary extends Component<
  { children: ReactNode; onFailed: () => void },
  { failed: boolean }
> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch() {
    // Reported upward rather than only swallowed. Rendering nothing and telling
    // nobody leaves a canvas that is blank for a reason the person cannot see —
    // and a preview that never arrives looks exactly like a model with no
    // shape to it.
    this.props.onFailed();
  }
  componentDidUpdate(prev: { children: ReactNode }) {
    if (prev.children !== this.props.children && this.state.failed) {
      this.setState({ failed: false });
    }
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

/** Capture a thumbnail of the framed model a few frames after it loads.
 *
 * Only frames that show the model as it is are counted, and waiting here rather
 * than mounting this later keeps it to one picture per model. */
function ThumbnailCapture({ versionId }: { versionId: number }) {
  const gl = useThree((s) => s.gl);
  const frames = useRef(0);
  const done = useRef(false);
  useFrame(() => {
    if (done.current) return;
    if (!picturesTheModel(viewportStore.get())) {
      frames.current = 0;
      return;
    }
    if (++frames.current > 3) {
      done.current = true;
      try {
        setThumbnail(versionId, gl.domElement.toDataURL("image/png"));
      } catch {
        /* tainted/again later */
      }
    }
  });
  return null;
}

export function Viewport() {
  const version = useActiveVersion();
  const bg = useCssVar("--viewport-bg");
  const gridMajor = useCssVar("--grid-major");
  const gridMinor = useCssVar("--grid-minor");
  const modelRef = useRef<THREE.Group>(null);

  const preview = useViewport((s) => s.preview);
  const { subject, onFailed } = usePreviewSubject(version, preview);
  const urls = subject.urls;
  const gridVisible = useViewport((s) => s.gridVisible);
  const axesVisible = useViewport((s) => s.axesVisible);

  const motion = useAssemblyMotion(version, subject.previewing, subject.parts);
  const accent = useCssVar("--accent");
  const { partGroups, onPartGroup } = usePartGroups(version?.id ?? null, accent);
  const scene = useSceneView(version, subject.previewing);
  const sceneView = scene.view;
  const drawing = viewerDrawing(urls.length > 0, scene);
  const lit = useMemo(() => new THREE.Color(accent), [accent]);
  const litColor = useCallback(() => lit, [lit]);
  // The part list shows the scene's tree while the scene is what is drawn.
  useEffect(() => {
    if (!sceneView || !version) return;
    viewportStore.setPartTree({
      url: drawnUrl(version, "assembly_glb"),
      nodes: sceneTree(sceneView.doc, sceneView.leaves, sceneView.ordinals),
    });
    return () => viewportStore.setPartTree(null);
  }, [sceneView, version]);
  // Where the parts reach fully apart, for the ground to cover as well.
  const [apartExtent, setApartExtent] = useState<THREE.Box3 | null>(null);
  // The model framed last, which the grid, the axes and the ground are sized
  // to. Kept when the view empties, since the camera stays where that model put
  // it.
  const [modelBox, setModelBox] = useState<THREE.Box3 | null>(null);
  const grid = gridConfig(modelBox);

  return (
    <div className="viewport" data-testid="viewport">
      <Canvas
        camera={{ fov: 50, position: START_CAMERA }}
        dpr={[1, 2]}
        shadows
        gl={{ preserveDrawingBuffer: true, logarithmicDepthBuffer: true }}
        // A click on nothing lets go of the part picked. react-three-fiber
        // calls this for a release close to its press, and for a right or a
        // double click as well, which choose nothing.
        onPointerMissed={(e: MouseEvent) => {
          if (e.type === "click" && viewportStore.get().tool === "none") viewportStore.selectPart(null);
        }}
      >
        <color attach="background" args={[bg]} />
        <ambientLight intensity={0.4} />
        <directionalLight position={[50, 100, 75]} intensity={0.8} />
        <SceneEnvironment />
        {gridVisible && (
          <Grid
            // Far wider than the fade at any size, so the grid fades out rather
            // than ending at the plane's edge.
            args={[200, 200]}
            cellColor={gridMinor}
            sectionColor={gridMajor}
            infiniteGrid
            fadeDistance={grid.fadeDistance}
            cellSize={grid.cellSize}
            sectionSize={grid.sectionSize}
          />
        )}
        {axesVisible && <axesHelper args={[grid.axes]} />}

        {drawing === "loading" && (
          <Html center>
            <span className="vp-loading">Loading model…</span>
          </Html>
        )}
        {(drawing === "scene" || drawing === "files") && (
          <GltfErrorBoundary onFailed={onFailed}>
            <Suspense
              fallback={
                <Html center>
                  <span className="vp-loading">Loading model…</span>
                </Html>
              }
            >
              {/* Bounds fits nothing itself: FitToModel fits, clips and refits
                  on resize by the drawn box of the model group, so nothing
                  else drawn (the ground, the measuring markers) is framed as
                  the model. Both live inside Suspense, so FitToModel mounts,
                  and fits, once the model has loaded. */}
              <Bounds key={JSON.stringify(urls)} margin={1.25}>
                <group
                  ref={modelRef}
                  onPointerDown={(e: ThreeEvent<PointerEvent>) => {
                    if (viewportStore.get().tool !== "measure") return;
                    e.stopPropagation();
                    const hit = firstDrawnHitOn(e.intersections, e.eventObject);
                    if (hit) viewportStore.addMeasurePoint([hit.point.x, hit.point.y, hit.point.z]);
                  }}
                  onClick={(e: ThreeEvent<MouseEvent>) => {
                    const picked = pickedPart(e.intersections, e.eventObject, partGroups.current, {
                      delta: e.delta,
                      tool: viewportStore.get().tool,
                    });
                    if (picked === undefined) return;
                    e.stopPropagation();
                    viewportStore.selectPart(picked);
                  }}
                >
                  {drawing === "scene" && sceneView ? (
                    <InstancedScene view={sceneView as SceneView} color={litColor} />
                  ) : (
                    <ModelParts
                      urls={urls}
                      parts={subject.parts}
                      fromAssemblyFile={subject.fromAssemblyFile}
                      names={subject.names}
                      placements={subject.placements}
                      onPartGroup={onPartGroup}
                      onUnusable={onFailed}
                    />
                  )}
                </group>
                <FitToModel modelRef={modelRef} />
                <ViewCommands modelRef={modelRef} />
                {/* Inside Bounds so it remounts, and measures, with every model. */}
                <ModelBox modelRef={modelRef} onBox={setModelBox} />
                <Appearance modelRef={modelRef} />
                <SectionPlane modelRef={modelRef} />
                <TriangleCounter modelRef={modelRef} />
                {subject.captureVersionId != null && (
                  <ThumbnailCapture versionId={subject.captureVersionId} />
                )}
                {/* Inside Bounds so it remounts with every model under the
                    Bounds key, and can widen the framing when parts leave. */}
                {motion && (
                  <AssemblyPlayer
                    motion={motion}
                    modelRef={modelRef}
                    partGroups={partGroups}
                    onApartBox={setApartExtent}
                  />
                )}
              </Bounds>
              <Ground model={modelBox} extent={apartExtent} />
              <Measure modelRef={modelRef} />
            </Suspense>
          </GltfErrorBoundary>
        )}

        <CameraRig />
        <GizmoHelper alignment="top-right" margin={[64, 64]}>
          <GizmoViewcube />
        </GizmoHelper>
      </Canvas>

      <ViewportToolbar />
      {/* One row rather than two corners — see `.vp-overlays`. */}
      <div className="vp-overlays">
        <Readout />
        <UnverifiedBanner version={version} previewing={subject.previewing} />
        <PreviewBanner />
      </div>

      {subject.emptyReason && <div className="viewport-empty">{subject.emptyReason}</div>}
    </div>
  );
}
