/** Export format picker + share link + print. */
import { useEffect, useRef, useState } from "react";

import {
  artifactUrl,
  type ArtifactKind,
  fetchFilamentLevel,
  type ScaleOffer,
  type FilamentLevel,
  fetchPrintCapability,
  gcodeUrl,
  type PrintCapability,
  type PartFileKind,
  printHeaders,
  sendVersionToPrinter,
  solidFileUrl,
  type SliceResult,
  type SlicedPlate,
  sliceVersion,
  type Version,
  wholeFileUrl,
} from "../api";
import { Button, Modal, Tooltip, useToast } from "../components";
import { errMessage } from "../errors";
import { BASE_URL } from "../routing";
import { fetchAndSave } from "./download";
import { givenName, partLabels } from "./partRows";
import {
  availableFormats,
  chipLabel,
  type DistinctPart,
  distinctParts,
  downloadFilename,
  FORMAT_META,
  PART_FILE_KINDS,
  partFilename,
  partsOf,
  partsHeldIfShort,
  shareUrl,
  wholeKinds,
} from "./exportFormats";
import { rowHeight, rowWindow } from "./rowWindow";

/** How tall a row of the windowed list of distinct parts is, in pixels. */
export const EXPORT_ROW_PX = 32;
import {
  DEFAULT_CLOSING,
  filamentNote,
  SCALED_MODEL_WARNING,
  sliceSummary,
  USB_TETHER_WARNING,
} from "./printSummary";
import { isUsbPrintingSupported } from "./usbPrinter";
import { useUsbPrint } from "./useUsbPrint";

/** Something the reader has to go and do before printing can work.
 *
 * Its own dialog rather than a toast: both cases are an instruction with a
 * place to go, and a message that dismisses itself is the wrong shape for one. */
type Notice = { title: string; body: string } | null;

/** A model that will not fit, and what could be printed instead.
 *
 * Its own state rather than a `Notice`, because it is a question with two
 * answers rather than something to acknowledge. The version id travels with it
 * for the reason the sliced numbers carry theirs: the active version moves
 * without a click, and answering yes must scale the model that was measured.
 */
type TooBig = { versionId: number; detail: string; offer: ScaleOffer } | null;

/** A slice, carrying the version it is a slice *of* and what can be done with it.
 *
 * The id travels with the numbers because the two must not come apart. This
 * component is not remounted when the active version changes, and that change
 * does not need a click: a chat or generation turn finishing re-reads the
 * project and moves the active version from an SSE event. Reading `version.id`
 * again at send time would then print whatever became current while the dialog
 * was open, under a summary describing something else.
 *
 * The capability travels with it for the same reason — the dialog must offer
 * what was true when the slice was made, not what a later poll says.
 */
type Sliced = {
  versionId: number;
  result: SliceResult;
  can: PrintCapability;
  /** What the machine said it had left when this was sliced, or null when it
   * had nothing to say. Carried with the slice for the same reason the
   * capability is: the dialog reports what was true when the numbers were made,
   * not what a later poll says. */
  level: FilamentLevel | null;
} | null;

/** What the dialog says happens after the numbers.
 *
 * Three cases, and telling them apart matters because two of them are the
 * reader's to fix and one is not. Somebody running this on their own machine
 * who has not set an address yet was being told the installation cannot reach a
 * printer, which is false and offers them nothing to do about it.
 */
export function closingFor(can: PrintCapability): string {
  if (can.can_send) return DEFAULT_CLOSING;
  if (can.mode === "auto" && !can.printer_configured && can.can_configure) {
    // "below", not "in Settings": the address moved here, and this dialog opens
    // over the panel that now holds it. Sending somebody to Settings would be
    // sending them past the box they are looking for.
    return "Add your printer's address below to send jobs straight to it.";
  }
  return "This installation cannot reach a printer, so take the file to yours.";
}

/** The part file kinds of `kinds`, as the panel shows them, in display order. */
function offered(kinds: PartFileKind[]) {
  return PART_FILE_KINDS.filter(({ kind }) => kinds.includes(kind));
}

export function ExportShare({ version }: { version: Version }) {
  const toast = useToast();
  /** The save in flight: a format of the version's own files, or a distinct
   * part's or the whole's file, keyed by what it saves. */
  const [busy, setBusy] = useState<string | null>(null);
  const [printStep, setPrintStep] = useState<"" | "slicing" | "sending" | "saving">("");
  const [sliced, setSliced] = useState<Sliced>(null);
  /** What `sliced` is *now*, readable from inside a handler that has awaited.
   *
   * `confirmUsbPrint` is a closure built during a render, and it awaits the
   * device chooser. Reading the state variable after that await answers with
   * what was true when the button was pressed, not with what is true when the
   * chooser comes back — so a dialog dismissed in between looked open, and the
   * print started anyway. A ref is the same object across renders, so writing
   * to it is visible through a closure that captured it earlier.
   */
  const slicedNow = useRef<Sliced>(null);
  useEffect(() => {
    slicedNow.current = sliced;
  }, [sliced]);
  const [notice, setNotice] = useState<Notice>(null);
  const [tooBig, setTooBig] = useState<TooBig>(null);
  /** Of a print on several plates: the plate whose request is in flight, whose
   * buttons are disabled meanwhile so a double click sends it once, and the
   * plates already sent. A click is a discrete event, so React renders the
   * disabled button before the next click is handled. */
  const [platesPending, setPlatesPending] = useState<ReadonlySet<number>>(new Set());
  const [sentPlates, setSentPlates] = useState<number[]>([]);
  // How far the list of a kit's distinct parts is scrolled, where it is long
  // enough to hold only the rows in view.
  const [partsTop, setPartsTop] = useState(0);
  // The USB flow keeps its own state: a chooser, a handshake and a stream are a
  // flow rather than a handler, and none of it is about offering formats.
  // `slicedNow` is what it reads to find out whether this dialog is still the
  // one that was open when the chooser went up.
  const { job: usb, choosing, start: startUsbPrint } = useUsbPrint(slicedNow, () =>
    setSliced(null),
  );
  // The package's own files, served only for looking at: the server refuses
  // every download and print of them, so none is offered.
  if (version.unverified) {
    return (
      <p className="export-unverified" role="note" data-testid="export-unverified">
        These files could not be shown to be ones this engine rebuilt, so this is an unverified
        preview: it can be looked at, not downloaded or printed. An item imported by an earlier
        release is rebuilt by removing it and importing its package again; a copy an earlier release
        made of one becomes this engine's own when each of its versions is run again.
      </p>
    );
  }
  const formats = availableFormats(version);
  // A version kept in solids keeps no file of any part: it is offered as its
  // distinct parts, each with its count, and as its whole.
  const distinct = distinctParts(version);
  if (formats.length === 0 && distinct === null) return null;
  const heldParts = rowWindow(distinct?.length ?? 0, partsTop, EXPORT_ROW_PX);
  const printable = formats.includes("stl") || distinct !== null;

  // Whether this browser can talk to a USB device at all. A browser fact rather
  // than a server one, so it is read here and never asked of `PrintCapability`
  // — the deployment has no way to know and no business deciding.
  const usbAvailable = isUsbPrintingSupported();
  // Web Serial is necessary and not sufficient: this streams the same bytes the
  // download saves, from the same route, so a deployment that will not serve
  // the G-code cannot be printed from either.
  const usbOffered = usbAvailable && sliced != null && sliced.can.can_download;
  // Where the deployment cannot reach a printer itself, USB is the only offer
  // that actually prints something, so it takes the emphasis the download had.
  const usbIsBest = usbOffered && sliced != null && !sliced.can.can_send;
  // Computed once: the dialog renders it, and calling it twice to ask whether
  // there is anything to render would ask the same question twice.
  const filament = sliced
    ? filamentNote(sliced.level, sliced.result.stats?.filament_grams)
    : "";
  // A model in parts that takes several plates: each is offered on its own row.
  const plates = sliced?.result.plates ?? null;

  async function download(kind: ArtifactKind) {
    const label = FORMAT_META[kind].label;
    const pieces = partsOf(version, kind);
    // Refused before anything is saved: pieces already on disk would read as
    // the model.
    const held = partsHeldIfShort(version, kind);
    if (held !== null) {
      toast.error(
        `Couldn't download ${label}`,
        `This model is in ${held} parts, but ${label} files are kept for only ${pieces.length} of them`,
      );
      return;
    }
    setBusy(kind);
    // What each piece is called, told apart where two would read alike, for the
    // message if one does not arrive.
    const labels = partLabels(version, pieces.map((piece) => piece.part));
    let saved = 0;
    try {
      if (pieces.length > 1) {
        // One click, one model, every file of it. Saving only the first piece
        // would hand back a third of a shelf and say it had succeeded, and the
        // reader has no way to notice the rest never arrived. Sequential rather
        // than parallel so the browser's own save prompts stay in order.
        for (const piece of pieces) {
          await fetchAndSave(
            artifactUrl(version.id, kind, piece.part),
            downloadFilename(version.id, kind, piece.part, givenName(version, piece.part)),
          );
          saved += 1;
        }
        toast.success(`${label} downloaded`, `${pieces.length} pieces`);
      } else {
        await fetchAndSave(artifactUrl(version.id, kind), downloadFilename(version.id, kind));
        toast.success(`${label} downloaded`);
      }
    } catch {
      // How far it got, because the pieces before the failure are already on
      // disk. A bare "couldn't download" reads as nothing having arrived, which
      // is the same silent half-delivery the loop above exists to prevent, only
      // moved one step later.
      toast.error(
        `Couldn't download ${label}`,
        pieces.length > 1
          ? `${saved} of ${pieces.length} pieces saved; ${labels[saved]} did not arrive`
          : "the artifact may be unavailable",
      );
    } finally {
      setBusy(null);
    }
  }

  /** Save one file of a version kept in solids: a distinct part's, or the whole's. */
  async function savePiece(key: string, url: string, filename: string, what: string) {
    setBusy(key);
    try {
      await fetchAndSave(url, filename);
      toast.success(`${what} downloaded`);
    } catch (error) {
      toast.error(`Couldn't download ${what}`, errMessage(error));
    } finally {
      setBusy(null);
    }
  }

  function savePart(part: DistinctPart, kind: PartFileKind, label: string) {
    return savePiece(
      `${part.solid}:${kind}`,
      solidFileUrl(version.id, part.solid, kind),
      partFilename(version.id, part, kind),
      `${part.name} ${label}`,
    );
  }

  function saveWhole(kind: PartFileKind, label: string) {
    return savePiece(
      `whole:${kind}`,
      wholeFileUrl(version.id, kind),
      `model_${version.id}.${kind}`,
      `Whole model ${label}`,
    );
  }

  /** Slice, then ask. Nothing reaches the printer from this half.
   *
   * What can be known cheaply is checked first: slicing a model for two minutes
   * only to report that this deployment cannot print at all wastes the reader's
   * time on a question that could have been asked immediately. A missing
   * printer address is *not* one of those cases any more — the job can still be
   * downloaded, which is the only thing a deployment in a datacentre could ever
   * have offered. */
  /** Whether this deployment can do anything at all with a sliced job.
   *
   * Checked before slicing, because slicing a model for two minutes only to
   * report that this deployment cannot print wastes the reader's time on a
   * question that could have been asked immediately. The mode comes first: a
   * build with printing switched off *and* no slicer would otherwise be told to
   * install one, which would not help. */
  function cannotPrint(capability: PrintCapability): boolean {
    if (capability.can_send || capability.can_download) return false;
    setNotice(
      capability.mode === "off"
        ? { title: "Printing is off", body: "This installation has printing switched off." }
        : { title: "No slicer yet", body: capability.slicer_hint },
    );
    return true;
  }

  /** What to do with a slice result, wherever it came from.
   *
   * Both the first call and the scaled second one land here, because both meet
   * the same three answers: no slicer, a refusal, a job. Written once so the
   * second cannot quietly keep a shorter list than the first — it had one, and
   * a slicer that went missing between the two calls came back as "couldn't
   * prepare this model" with the install hint as the body. */
  function settle(
    target: number,
    result: SliceResult,
    capability: PrintCapability,
    level: FilamentLevel | null,
  ) {
    if (result.slicer_missing) {
      setNotice({ title: "No slicer yet", body: result.detail });
      return;
    }
    if (!result.ok) {
      // A refusal that has something to offer is a question rather than a dead
      // end. Most of the catalogue is furniture at real scale, so for that half
      // "it will not fit" was always the last word.
      if (result.scale_offer) {
        setTooBig({ versionId: target, detail: result.detail, offer: result.scale_offer });
        return;
      }
      toast.error("Couldn't prepare this model", result.detail);
      return;
    }
    setSentPlates([]);
    setSliced({ versionId: target, result, can: capability, level });
  }

  /** Run one plate's request with that plate's buttons disabled until it ends,
   *  whatever other plates' requests end meanwhile. */
  async function onePlate(plate: SlicedPlate, request: () => Promise<void>) {
    setPlatesPending((pending) => new Set(pending).add(plate.plate));
    try {
      await request();
    } finally {
      setPlatesPending((pending) => {
        const left = new Set(pending);
        left.delete(plate.plate);
        return left;
      });
    }
  }

  async function print() {
    const target = version.id;
    setPrintStep("slicing");
    try {
      const capability = await fetchPrintCapability();
      if (cannotPrint(capability)) return;

      // Asked alongside the slice rather than before it. Slicing is the slow
      // step, so the round trip to the printer costs nothing on the clock — and
      // a printer that is off, absent or has no cartridge answers `ok: false`
      // rather than throwing, so it cannot stop a print being offered.
      // Plates asked for: this panel offers each plate of a print that takes
      // several, where a caller that knows of one job only is refused instead.
      const [result, level] = await Promise.all([
        sliceVersion(target, { plates: true }),
        fetchFilamentLevel().catch(() => null),
      ]);
      settle(target, result, capability, level);
    } catch (err) {
      toast.error("Couldn't prepare this model", errMessage(err));
    } finally {
      setPrintStep("");
    }
  }

  /** Slice it again, small enough to fit, because somebody said to.
   *
   * A second call rather than a flag carried from the first, so the model is
   * only ever scaled as the answer to a question that was asked. That is kept
   * here, by there being no other place the flag is set; the route will accept
   * it on a first call, and declines to scale a model that fits regardless.
   */
  async function confirmScaled() {
    if (!tooBig) return;
    const target = tooBig.versionId;
    setTooBig(null);
    setPrintStep("slicing");
    try {
      const capability = await fetchPrintCapability();
      if (cannotPrint(capability)) return;
      const [result, level] = await Promise.all([
        sliceVersion(target, { scaleToFit: true, plates: true }),
        fetchFilamentLevel().catch(() => null),
      ]);
      settle(target, result, capability, level);
    } catch (err) {
      toast.error("Couldn't prepare this model", errMessage(err));
    } finally {
      setPrintStep("");
    }
  }

  /** The half that commits material. Only reachable through the dialog.
   *
   * Sends the version the dialog described, not whichever is active now. Of a
   * print on several plates it sends the plate pressed, and the dialog stays
   * open for the others. */
  async function confirmSend(plate?: SlicedPlate) {
    if (!sliced) return;
    if (plate) {
      const target = sliced.versionId;
      await onePlate(plate, async () => {
        try {
          const result = await sendVersionToPrinter(target, plate.plate);
          if (result.ok) {
            setSentPlates((sent) => [...sent, plate.plate]);
            toast.success(`Plate ${plate.plate} sent to the printer`, "Check the printer to start the job.");
          } else toast.error("Couldn't reach the printer", result.detail);
        } catch (err) {
          toast.error("Couldn't reach the printer", errMessage(err));
        }
      });
      return;
    }
    const target = sliced.versionId;
    setSliced(null);
    setPrintStep("sending");
    try {
      const result = await sendVersionToPrinter(target);
      if (result.ok) toast.success("Sent to the printer", "Check the printer to start the job.");
      else toast.error("Couldn't reach the printer", result.detail);
    } catch (err) {
      toast.error("Couldn't reach the printer", errMessage(err));
    } finally {
      setPrintStep("");
    }
  }

  /** Hand the job over as a file, for a printer this machine cannot reach. Of a
   * print on several plates, the plate pressed, with the dialog left open for
   * the others. */
  async function confirmDownload(plate?: SlicedPlate) {
    if (!sliced) return;
    const target = sliced.versionId;
    if (plate) {
      const name = `model_${target}_plate_${plate.plate}_of_${sliced.result.plates?.length ?? 0}.gcode`;
      await onePlate(plate, async () => {
        try {
          await fetchAndSave(gcodeUrl(target, plate.plate), name, { headers: printHeaders() });
          toast.success(`Plate ${plate.plate} downloaded`, "Send it to your printer the way you normally would.");
        } catch (err) {
          toast.error("Couldn't save the G-code", errMessage(err));
        }
      });
      return;
    }
    setSliced(null);
    setPrintStep("saving");
    try {
      const name = `model_${target}.gcode`;
      await fetchAndSave(gcodeUrl(target), name, { headers: printHeaders() });
      toast.success("G-code downloaded", "Send it to your printer the way you normally would.");
    } catch (err) {
      toast.error("Couldn't save the G-code", errMessage(err));
    } finally {
      setPrintStep("");
    }
  }

  /** Hand the print to the USB flow, and show what it hands back.
   *
   * The whole of the streaming lives in the hook; what belongs here is the one
   * thing the panel owns — a dialog for something the reader has to go and do,
   * which is what "that port is not a printer" is.
   */
  async function confirmUsbPrint(plate?: SlicedPlate) {
    if (!sliced) return;
    const said = await startUsbPrint(sliced.versionId, plate?.plate);
    if (said) setNotice(said);
  }

  function share() {
    const url = shareUrl(location.origin, BASE_URL, version.project_id, version.id);
    navigator.clipboard
      .writeText(url)
      .then(() => toast.success("Share link copied"))
      .catch(() => toast.error("Couldn't copy link"));
  }

  const printLabel =
    printStep === "slicing"
      ? "Preparing…"
      : printStep === "sending"
        ? "Sending…"
        : printStep === "saving"
          ? "Saving…"
          : "⎙ Print";

  return (
    <div className="export">
      {distinct && (
        <ul
          className={heldParts.windowed ? "export-parts windowed" : "export-parts"}
          style={heldParts.windowed ? rowHeight(EXPORT_ROW_PX) : undefined}
          aria-label="Parts"
          onScroll={heldParts.windowed ? (e) => setPartsTop(e.currentTarget.scrollTop) : undefined}
        >
          {heldParts.before > 0 && <li aria-hidden="true" style={{ height: heldParts.before }} />}
          {distinct.slice(heldParts.start, heldParts.end).map((part) => (
            <li key={part.solid} className="export-part">
              <span className="export-part-name">
                {part.name}
                {part.count > 1 && <span className="export-part-count"> × {part.count}</span>}
              </span>
              {offered(part.kinds).map(({ kind, label, desc }) => (
                <Tooltip key={kind} label={desc}>
                  <button
                    className="export-chip"
                    aria-label={`${part.name} ${label}`}
                    disabled={busy != null}
                    onClick={() => savePart(part, kind, label)}
                  >
                    {busy === `${part.solid}:${kind}` ? "…" : label}
                  </button>
                </Tooltip>
              ))}
            </li>
          ))}
          {heldParts.after > 0 && <li aria-hidden="true" style={{ height: heldParts.after }} />}
          <li className="export-part">
            <span className="export-part-name">Whole model</span>
            {offered(wholeKinds(version)).map(({ kind, label, desc }) => (
              <Tooltip key={kind} label={desc}>
                <button
                  className="export-chip"
                  aria-label={`Whole model ${label}`}
                  disabled={busy != null}
                  onClick={() => saveWhole(kind, label)}
                >
                  {busy === `whole:${kind}` ? "…" : label}
                </button>
              </Tooltip>
            ))}
          </li>
        </ul>
      )}
      <div className="export-formats">
        {/* Kept in solids, its distinct parts above are its files: a part
            file of its own, where one was also kept, is one of them placed. */}
        {(distinct ? [] : formats).map((kind) => (
          <Tooltip key={kind} label={FORMAT_META[kind].desc}>
            <button
              className="export-chip"
              disabled={busy != null}
              onClick={() => download(kind)}
            >
              {busy === kind ? "…" : chipLabel(version, kind)}
            </button>
          </Tooltip>
        ))}
      </div>
      <div className="export-actions">
        {printable && (
          <Tooltip label="Slice this model for your 3D printer">
            <Button size="sm" variant="ghost" disabled={printStep !== ""} onClick={print}>
              {printLabel}
            </Button>
          </Tooltip>
        )}
        <Button size="sm" variant="ghost" onClick={share}>
          ↗ Share
        </Button>
      </div>

      <Modal
        open={sliced != null}
        onOpenChange={(open) => !open && setSliced(null)}
        title={
          plates
            ? `Ready to print ${plates.length} plates`
            : sliced?.can.can_send
              ? "Send this to the printer?"
              : "Ready to print"
        }
        description={
          sliced && plates ? (
            <>
              {sliced.result.detail} {closingFor(sliced.can)}
              {/* One plate on the bed at a time: the next is printed where the
                  last one was, so it waits until that one is taken off. */}
              {sliced.can.can_send && (
                <span className="print-plate-next"> Send the next plate once the bed is clear.</span>
              )}
              {sliced.result.warning && (
                <span className="print-slicer-warning"> {sliced.result.warning}</span>
              )}
              {usbOffered && <span className="print-tether"> Over USB: {USB_TETHER_WARNING}</span>}
            </>
          ) : sliced ? (
            <>
              {sliceSummary(sliced.result.stats, closingFor(sliced.can))}
              {/* That this is not the model as it was drawn. The figures above
                  are the slicer's own and describe the scaled object without
                  ever saying it is one, and the decision to scale was made a
                  dialog ago — so the last screen before the material is
                  committed says which model this is. */}
              {sliced.result.scaled && (
                <span className="print-scaled"> Scaled down to fit the bed.</span>
              )}
              {/* What the machine has left, next to what this will take. The
                  pair is the whole question somebody is answering here. */}
              {filament && <span className="print-filament"> {filament}</span>}
              {/* What the slicer said while still producing a job. It matters
                  most on a scaled model, where the tool proposed the shape that
                  is now hard to print. */}
              {sliced.result.warning && (
                <span className="print-slicer-warning"> {sliced.result.warning}</span>
              )}
              {/* Stated here rather than after the click, because keeping a tab
                  open for the length of a print is the cost being weighed
                  against the walk to the printer — and only the USB option
                  carries it. */}
              {usbOffered && <span className="print-tether"> Over USB: {USB_TETHER_WARNING}</span>}
            </>
          ) : (
            ""
          )
        }
      >
        {sliced && plates && (
          <ul className="print-plates" data-testid="print-plates">
            {plates.map((plate) => (
              <li key={plate.plate} className="print-plate">
                <span className="print-plate-label">
                  Plate {plate.plate}: {plate.parts.join(", ")}.{" "}
                  {sliceSummary(plate.stats, "")}
                  {sentPlates.includes(plate.plate) && (
                    <span className="print-plate-sent"> Sent.</span>
                  )}
                </span>
                {sliced.can.can_download && (
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    aria-label={`Download plate ${plate.plate}`}
                    disabled={platesPending.has(plate.plate)}
                    onClick={() => confirmDownload(plate)}
                  >
                    Download
                  </Button>
                )}
                {usbOffered && (
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    disabled={choosing || platesPending.has(plate.plate)}
                    aria-label={`Print plate ${plate.plate} over USB`}
                    onClick={() => confirmUsbPrint(plate)}
                  >
                    USB
                  </Button>
                )}
                {sliced.can.can_send && (
                  <Button
                    type="button"
                    size="sm"
                    variant="primary"
                    aria-label={`Send plate ${plate.plate}`}
                    disabled={platesPending.has(plate.plate)}
                    onClick={() => confirmSend(plate)}
                  >
                    Send
                  </Button>
                )}
              </li>
            ))}
          </ul>
        )}
        <div className="modal-footer">
          <Button type="button" variant="ghost" onClick={() => setSliced(null)}>
            {plates ? "Done" : "Cancel"}
          </Button>
          {!plates && sliced?.can.can_download && (
            <Button
              type="button"
              variant={sliced?.can.can_send || usbIsBest ? "ghost" : "primary"}
              onClick={() => confirmDownload()}
            >
              Download G-code
            </Button>
          )}
          {!plates && usbOffered && (
            <Button
              type="button"
              variant={usbIsBest ? "primary" : "ghost"}
              disabled={choosing}
              onClick={() => confirmUsbPrint()}
            >
              Print over USB
            </Button>
          )}
          {!plates && sliced?.can.can_send && (
            <Button type="button" variant="primary" onClick={() => confirmSend()}>
              Send to printer
            </Button>
          )}
        </div>
      </Modal>

      <Modal
        open={usb != null}
        /* Deliberately not dismissable. Esc and a click outside both arrive
           here, and either one closing this would leave a print running with
           nothing on screen saying so — and no way back to the Stop button.
           Ending a print is what Stop is for. */
        onOpenChange={() => undefined}
        title="Printing over USB"
        description={
          usb?.phase === "connecting"
            ? "Looking for a printer on that port… this can take a few seconds."
            : `${usb?.sent ?? 0} of ${usb?.total ?? 0} lines sent. ${USB_TETHER_WARNING}`
        }
      >
        <div className="modal-footer">
          <Button
            type="button"
            variant="danger"
            // Enabled in both phases. Connecting can take four baud candidates
            // and a port open apiece, and a disabled Stop over a dialog that
            // cannot be dismissed leaves no way out of it at all.
            onClick={() => usb?.controller.abort()}
          >
            Stop
          </Button>
        </div>
      </Modal>

      <Modal
        open={tooBig != null}
        onOpenChange={(open) => !open && setTooBig(null)}
        title="Too big for this printer"
        description={
          tooBig ? (
            <>
              {tooBig.detail}
              <span className="print-scale">
                {" "}
                Scaled to about {tooBig.offer.percent}% it would be{" "}
                {tooBig.offer.size.join(" × ")} mm.
              </span>
              {/* Before the decision, not after: what comes out is a model of
                  the thing rather than a smaller one of it, and only the reader
                  knows which of those they wanted. */}
              <span className="print-scale-warning"> {SCALED_MODEL_WARNING}</span>
            </>
          ) : (
            ""
          )
        }
      >
        <div className="modal-footer">
          <Button type="button" variant="ghost" onClick={() => setTooBig(null)}>
            Cancel
          </Button>
          <Button type="button" variant="primary" onClick={confirmScaled}>
            Scale it and print
          </Button>
        </div>
      </Modal>

      <Modal
        open={notice != null}
        onOpenChange={(open) => !open && setNotice(null)}
        title={notice?.title ?? ""}
        description={notice?.body ?? ""}
      >
        <div className="modal-footer">
          <Button type="button" variant="primary" onClick={() => setNotice(null)}>
            Got it
          </Button>
        </div>
      </Modal>
    </div>
  );
}
