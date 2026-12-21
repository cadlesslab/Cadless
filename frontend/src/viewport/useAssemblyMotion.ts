/** The assembly motion of what the viewport is drawing, when it has one.
 *
 * Fetched only for a version whose rows say it carries one, so every other
 * version costs no request, and never while a preview is up — what is on
 * screen then is not this version, and its parts are not the ones the motion
 * names. Held against the version it was fetched for, so a new version shows no
 * control until its own answer arrives, and an answer that arrives after the
 * version changed is dropped.
 *
 * A failure of any kind — not found, the network, a payload that does not
 * describe the parts drawn — is no motion. The model is still drawn, just not
 * played, and an error toast about a control nobody asked for would be noise. */
import { useEffect, useMemo, useState } from "react";

import { getAssemblyMotion, hasAssemblyMotion, type Version } from "../api";
import { parseChapters, parseMotion, type Motion } from "./assemblyMotion";
import { useViewport, viewportStore } from "./viewportStore";

export function useAssemblyMotion(
  version: Version | null,
  previewing: boolean,
  parts: number[],
): Motion | null {
  // Keyed on the id rather than the object, so a fresh copy of the same
  // version does not ask again.
  const id = version && !previewing && hasAssemblyMotion(version) ? version.id : null;
  // Which route the motion comes from goes with the id: a version's answer
  // does not change while it is open.
  const unverified = version?.unverified ?? false;
  const [fetched, setFetched] = useState<{ id: number; raw: unknown } | null>(null);

  useEffect(() => {
    if (id == null) return;
    let alive = true;
    getAssemblyMotion({ id, unverified }).then(
      (raw) => alive && setFetched({ id, raw }),
      // Recorded as an answer of nothing rather than left unset, so the
      // rejection is handled here and says what it means: no control.
      () => alive && setFetched({ id, raw: null }),
    );
    return () => {
      alive = false;
    };
  }, [id, unverified]);

  // The parts arrive as a new list on every render, so they are compared by
  // what they hold. Compared as a list, the motion would be rebuilt on every
  // render, and the player resets the play each time it is handed a new one.
  const drawn = JSON.stringify(parts);
  const read = useMemo(() => {
    if (!fetched || fetched.id !== id) return null;
    const ordinals = JSON.parse(drawn) as number[];
    const flat = parseMotion(fetched.raw, ordinals);
    return flat && { flat, chapters: parseChapters(fetched.raw, ordinals) };
  }, [fetched, id, drawn]);

  // A motion with chapters plays the one chosen, showing only its parts; the
  // last is the whole. One without plays flat, every part shown.
  const chapters = read?.chapters ?? null;
  useEffect(() => {
    viewportStore.setAssemblyChapters(
      chapters ? chapters.map(({ name, count }) => ({ name, count })) : [],
    );
    return () => viewportStore.setAssemblyChapters([]);
  }, [chapters]);
  const chosen = useViewport((s) => s.assemblyChapter);
  const chapter = chapters?.[Math.min(chosen, chapters.length - 1)] ?? null;
  const shows = chapter && chapter !== chapters?.[chapters.length - 1] ? chapter.parts : null;
  useEffect(() => {
    viewportStore.setChapterParts(shows);
    return () => viewportStore.setChapterParts(null);
  }, [shows]);
  return chapter ? chapter.motion : (read?.flat ?? null);
}
