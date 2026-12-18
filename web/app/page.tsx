"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import type { Box, Span, Stroke } from "./editor-types";

const Overlay = dynamic(() => import("./overlay"), { ssr: false });
type Media = { id: string; name: string; width: number; height: number; sar?: string; fps: string; frames: number; duration: number; audio: { codec_name: string }[] };
type Job = { id: string; kind: "analysis" | "preview" | "export"; status: string; detail: string; progress: number; start_frame?: number; extension?: string;
  result?: { track: Span[]; warning: string; automatic_coverage: number; fade_frames?: number } };
type Template = { id: string; name: string };
type Preset = "balanced" | "maximum" | "lossless" | "archive";
type Mode = "inpaint" | "reconstruct" | "flat" | "inverse" | "lettering";
type Review = { preview: Job; media: Media; settings: {
  track: Span[]; preset: Preset; mode: Mode; padding?: number; template_id: string | null;
  space: "encoded" | "linear"; audio: "copy" | "convert";
  lettering_polarity?: "auto" | "dark" | "light";
} };

const pending = (job: Job | null) => job?.status === "queued" || job?.status === "running";
const outputUrl = (job: Job) => `/api/jobs/${job.id}/output`;
const zeroTrack = (media: Media): Span[] => [{ start: 0, end: media.frames, box: null, confidence: "missing", strokes: [] }];
const fraction = (value: string) => {
  const [n, d = 1] = value.split("/").map(Number);
  return n / d;
};
const formatTime = (time: number) => {
  const whole = Math.floor(time);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}.${String(Math.floor((time - whole) * 100)).padStart(2, "0")}`;
};

async function api<T>(path: string, method = "GET", data?: unknown): Promise<T> {
  const form = data instanceof FormData;
  const response = await fetch(path, {
    method, headers: { "X-CleanFrame": "local", ...(form ? {} : { "Content-Type": "application/json" }) },
    body: data === undefined ? undefined : form ? data : JSON.stringify(data),
  });
  const value = await response.json();
  if (!response.ok) throw new Error(typeof value.detail === "string" ? value.detail :
    (Array.isArray(value.detail) ? value.detail.map((item: { msg: string }) => item.msg).join(" ") : "The request failed."));
  return value as T;
}

function uploadVideo(file: File, onProgress: (progress: number | null) => void): Promise<Media> {
  const form = new FormData();
  form.append("file", file);
  form.append("authorized", "true");

  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/videos");
    request.setRequestHeader("X-CleanFrame", "local");
    request.responseType = "json";
    request.upload.onprogress = (event) => onProgress(event.lengthComputable ? event.loaded / event.total : null);
    request.upload.onload = () => onProgress(1);
    request.onload = () => {
      if (request.status >= 200 && request.status < 300 && request.response?.id) resolve(request.response);
      else reject(new Error(typeof request.response?.detail === "string" ? request.response.detail :
        `CleanFrame could not import this file (HTTP ${request.status}).`));
    };
    request.onerror = () => reject(new Error("The connection to CleanFrame stopped during import. Check that the local server is running and try again."));
    request.send(form);
  });
}

export default function Home() {
  const [media, setMedia] = useState<Media | null>(null);
  const [track, setTrack] = useState<Span[]>([]);
  const [job, setJob] = useState<Job | null>(null);
  const [preview, setPreview] = useState<Job | null>(null);
  const [exported, setExported] = useState<Job | null>(null);
  const [history, setHistory] = useState<Job[]>([]);
  const [frame, setFrame] = useState(0);
  const [authorized, setAuthorized] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [tool, setTool] = useState<"view" | "box" | "brush">("view");
  const [radius, setRadius] = useState(12);
  const [mode, setMode] = useState<Mode>("inpaint");
  const [reconstructionReady, setReconstructionReady] = useState(false);
  const [padding, setPadding] = useState(8);
  const [polarity, setPolarity] = useState<"auto" | "dark" | "light">("auto");
  const [template, setTemplate] = useState<Template | null>(null);
  const [space, setSpace] = useState<"encoded" | "linear">("encoded");
  const [preset, setPreset] = useState<Preset>("lossless");
  const [audio, setAudio] = useState<"copy" | "convert">("copy");
  const [previewSeconds, setPreviewSeconds] = useState(4);
  const [approved, setApproved] = useState(false);
  const [range, setRange] = useState<[number, number] | null>(null);
  const [manualBox, setManualBox] = useState<Box>([0, 0, 60, 30]);
  const [pane, setPane] = useState({ width: 600, height: 420 });
  const viewport = useRef<HTMLDivElement>(null);
  const source = useRef<HTMLVideoElement>(null);
  const before = useRef<HTMLVideoElement>(null);
  const after = useRef<HTMLVideoElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const ignoredAnalysis = useRef<string | null>(null);
  const sourceFrameDuration = media ? 1 / fraction(media.fps) : 1;
  const span = track.find((item) => item.start <= frame && item.end > frame);
  const unresolved = track.filter((item) => item.confidence === "review" || item.confidence === "missing");
  const missing = track.some((item) => !item.box && item.confidence !== "skip");
  const wholeClip: [number, number] = [0, media?.frames ?? 1];
  const selectedRange = range ?? (tool === "box" || !span ? wholeClip : [span.start, span.end]);
  const fullRange = selectedRange[0] === 0 && selectedRange[1] === wholeClip[1];
  const canEdit = !!media && !loading && (!pending(job) || job?.kind === "analysis");
  const jobsBusy = pending(job) || loading;

  useEffect(() => {
    const node = viewport.current;
    if (!node) return;
    const observer = new ResizeObserver(([entry]) => setPane({ width: Math.floor(entry.contentRect.width), height: Math.floor(entry.contentRect.height) }));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const reviewId = new URLSearchParams(window.location.search).get("review");
    api<Job[]>("/api/jobs").then(setHistory).catch(() => {});
    api<{ reconstruction: boolean }>("/api/capabilities").then(({ reconstruction }) => {
      setReconstructionReady(reconstruction);
      if (reconstruction && !reviewId) setMode("reconstruct");
    }).catch(() => {});
    if (!reviewId) return;
    setLoading(true);
    api<Review>(`/api/jobs/${encodeURIComponent(reviewId)}/review`).then(({ preview, media, settings }) => {
      setMedia(media);
      setTrack(settings.track);
      setMode(settings.mode);
      setPreset(settings.preset);
      setPadding(settings.padding ?? 0);
      setPolarity(settings.lettering_polarity ?? "dark");
      setSpace(settings.space);
      setAudio(settings.audio);
      setTemplate(settings.template_id ? { id: settings.template_id, name: "Saved RGBA template" } : null);
      setPreview(preview);
      setFrame(preview.start_frame ?? 0);
    }).catch((problem: Error) => setError(problem.message)).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (!job || !pending(job)) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const current = await api<Job>(`/api/jobs/${job.id}`);
        if (!live) return;
        if (pending(current)) {
          setJob(current);
          timer = setTimeout(poll, 500);
          return;
        }
        setJob(current);
        if (current.status === "complete") {
          if (current.kind === "analysis" && current.result && ignoredAnalysis.current !== current.id) {
            setTrack(current.result.track);
            setRange(null);
            const fades = current.result.fade_frames ? ` Check ${current.result.fade_frames} frames added around fades.` : "";
            setNotice(`${Math.round(current.result.automatic_coverage * 100)}% automatic coverage.${fades} ${current.result.warning}`);
          }
          if (current.kind === "preview") setPreview(current);
          if (current.kind === "export") setExported(current);
        } else if (current.status === "failed") setError(current.detail);
        setHistory(await api<Job[]>("/api/jobs"));
      } catch (problem) {
        if (live) {
          setError(problem instanceof Error ? problem.message : String(problem));
          timer = setTimeout(poll, 1000);
        }
      }
    };
    timer = setTimeout(poll, 250);
    return () => { live = false; clearTimeout(timer); };
  // Progress updates keep the same job and therefore the same poll.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job?.id, job?.status === "complete" || job?.status === "failed" || job?.status === "cancelled" || job?.status === "interrupted"]);

  function invalidate() {
    setPreview(null);
    setApproved(false);
    setExported(null);
  }

  async function run(action: () => Promise<void>) {
    setError("");
    setLoading(true);
    try { await action(); }
    catch (problem) { setError(problem instanceof Error ? problem.message : String(problem)); }
    finally { setLoading(false); }
  }

  function chooseFile(file?: File) {
    if (!file || jobsBusy) return;
    setError("");
    setAuthorized(false);
    setUploadProgress(null);
    setSelectedFile(file);
  }

  function importSelectedFile() {
    if (!selectedFile || !authorized || jobsBusy) return;
    void run(async () => {
      setUploadProgress(0);
      const imported = await uploadVideo(selectedFile, setUploadProgress);
      setSelectedFile(null); setAuthorized(false); setUploadProgress(null);
      setMedia(imported); setTrack(zeroTrack(imported)); setFrame(0); setRange(null); setTool("view");
      setJob(null); setNotice(""); setPolarity("auto"); invalidate();
      setJob(await api<Job>("/api/jobs/analysis", "POST", { media_id: imported.id }));
    });
  }

  function seek(value: number) {
    if (!media) return;
    const target = Math.min(media.frames - 1, Math.max(0, Math.round(value)));
    if (source.current) {
      source.current.pause();
      source.current.currentTime = (target + 0.1) * sourceFrameDuration;
    }
    setFrame(target);
  }

  function replace(selection: [number, number], next: Pick<Span, "box" | "strokes" | "confidence">) {
    if (!canEdit || !media) return false;
    const [start, end] = selection;
    if (!(0 <= start && start < end && end <= media.frames)) {
      setError("Enter a valid frame range. Its end frame is exclusive.");
      return false;
    }
    if (next.box) {
      const [x, y, w, h] = next.box;
      if (![x, y, w, h].every(Number.isInteger) || x < 0 || y < 0 || w < 1 || h < 1 || x + w > media.width ||
          y + h > media.height || w * h > media.width * media.height * 0.15) {
        setError("The region must fit inside the frame and cover at most 15% of it.");
        return false;
      }
    }
    setError("");
    if (job?.kind === "analysis" && pending(job)) ignoredAnalysis.current = job.id;
    setTrack((previous) => {
      const kept: Span[] = [];
      for (const item of previous) {
        if (item.end <= start || item.start >= end) kept.push(item);
        else {
          if (item.start < start) kept.push({ ...item, end: start });
          if (item.end > end) kept.push({ ...item, start: end });
        }
      }
      return [...kept, { start, end, ...next }].sort((a, b) => a.start - b.start);
    });
    invalidate();
    return true;
  }

  function setBox(box: Box) {
    if (!replace(selectedRange, { box, strokes: [], confidence: "manual" })) return;
    setManualBox(box);
    if (frame < selectedRange[0] || frame >= selectedRange[1]) seek(selectedRange[0]);
    setNotice(fullRange ? "Removal box applied to the whole video."
      : `Removal box applied to frames ${selectedRange[0]}–${selectedRange[1] - 1}.`);
  }

  function drawBox() {
    if (!canEdit) return;
    source.current?.pause();
    setTool("box");
  }

  function addStroke(stroke: Stroke) {
    if (span?.box) replace(selectedRange, { box: span.box, strokes: [...span.strokes, stroke], confidence: "manual" });
  }

  function nextFlag() {
    const next = unresolved.find((item) => item.start > frame) ?? unresolved[0];
    if (next) { setRange(null); seek(next.start); }
  }

  function settings() {
    return { media_id: media?.id, track, preset, mode, template_id: template?.id ?? null, space, audio,
      padding: mode === "inverse" ? 0 : padding, lettering_polarity: polarity };
  }

  function resetCompare() {
    if (before.current && preview) {
      before.current.pause();
      before.current.currentTime = (preview.start_frame ?? 0) * sourceFrameDuration;
    }
  }

  function followCompare() {
    if (!before.current || !after.current || !preview) return;
    const desired = (preview.start_frame ?? 0) * sourceFrameDuration + after.current.currentTime;
    if (Math.abs(before.current.currentTime - desired) > 0.04) before.current.currentTime = desired;
  }

  const naturalWidth = media ? media.width * fraction(media.sar ?? "1") : 0;
  const viewScale = media ? Math.min(pane.width / naturalWidth, pane.height / media.height) : 1;
  const displayWidth = media ? Math.max(1, naturalWidth * viewScale) : 0;
  const displayHeight = media ? Math.max(1, media.height * viewScale) : 0;
  const active = pending(job) ? job : null;

  return <>
    <header className="topbar">
      <a href="/" className="brand"><span className="brand-mark" aria-hidden="true"><i /><i /><i /><i /></span><span>CleanFrame</span></a>
      <div className="local"><b aria-hidden="true" /> Local workspace</div>
    </header>
    <main>
      <div className="page-head">
        <div><h1>Watermark editor</h1><p>Find, review, and restore overlays in your videos.</p></div>
        <button className="primary" disabled={jobsBusy} onClick={() => fileInput.current?.click()}>
          <span aria-hidden="true">↑</span> {media ? "Choose another video" : "Choose video"}
        </button>
        <input ref={fileInput} type="file" hidden accept=".mp4,.mov,video/mp4,video/quicktime" onChange={(e) => {
          chooseFile(e.target.files?.[0]); e.target.value = "";
        }} />
      </div>
      {error && <p className="panel import-alert error" role="alert">{error}</p>}
      {selectedFile && <form className="panel import-card" onSubmit={(event) => {
        event.preventDefault(); importSelectedFile();
      }}>
        <div className="import-selection">
          <div><h2>Ready to import</h2><p className="selected-file" title={selectedFile.name}>{selectedFile.name}</p></div>
          <span className="mono muted">{(selectedFile.size / (1024 * 1024)).toFixed(1)} MB</span>
        </div>
        <label className="permit"><input type="checkbox" checked={authorized} disabled={loading}
          onChange={(event) => setAuthorized(event.target.checked)} /> I own this video or have permission to edit it</label>
        <div className="field-actions">
          <button className="primary" type="submit" disabled={!authorized || jobsBusy}>Import video</button>
          <button type="button" disabled={loading} onClick={() => {
            setSelectedFile(null); setAuthorized(false); setUploadProgress(null); setError("");
          }}>Clear selection</button>
        </div>
        {loading && <div className="import-progress" role="status">
          <span>{uploadProgress === 1 ? "Checking the video and preparing playback…" :
            uploadProgress === null ? "Copying the video locally…" : `Copying the video locally… ${Math.round(uploadProgress * 100)}%`}</span>
          <progress aria-label="Video import progress" max={1} value={uploadProgress === null || uploadProgress === 1 ? undefined : uploadProgress} />
        </div>}
      </form>}
      <section className="workspace" aria-label="Editing workspace">
        <div className="left">
          <section className="panel viewer">
            <div className="panel-head"><h2>Source viewer</h2>{media && <span className="mono muted">{media.width} × {media.height} · {Number(fraction(media.fps).toFixed(3))} fps</span>}</div>
            {media && <div className="draw-toolbar">
              <button className={tool === "box" ? undefined : "primary"} disabled={!canEdit} aria-pressed={tool === "box"}
                onClick={drawBox}>Draw removal box</button>
              {tool === "box" && <span className="small muted">Drag around the whole mark, including its outline. Applies to {fullRange ? "the whole video" : "the selected frame range"}.</span>}
            </div>}
            <div className="viewport" ref={viewport} onDragOver={(e) => e.preventDefault()} onDrop={(e) => {
              e.preventDefault(); chooseFile(e.dataTransfer.files[0]);
            }}>
              {media ? <div className="video-wrap" style={{ width: displayWidth, height: displayHeight }}>
                <video ref={source} src={`/api/videos/${media.id}/playback`} preload="metadata" playsInline
                  onLoadedMetadata={() => {
                    if (source.current && preview?.start_frame) source.current.currentTime = preview.start_frame * sourceFrameDuration;
                  }} onTimeUpdate={() => {
                    if (source.current) setFrame(Math.min(media.frames - 1, Math.floor((source.current.currentTime + 0.00001) / sourceFrameDuration)));
                  }} onError={() => setError("This browser could not play the local preview. Try Microsoft Edge or Chrome.")} />
                <Overlay width={displayWidth} height={displayHeight} sourceWidth={media.width} sourceHeight={media.height}
                  span={span} tool={canEdit ? tool : "view"} radius={radius} padding={mode === "inverse" ? 0 : padding}
                  onBox={setBox} onStroke={addStroke} />
              </div> : <div className="empty">
                <div className="empty-icon" aria-hidden="true"><span /></div>
                <h3>Choose a video or drop it here</h3>
                <p>MP4 or MOV · H.264 SDR · any aspect ratio</p>
              </div>}
            </div>
            <div className="transport">
              <button disabled={!media} aria-label="Play or pause source" onClick={() => {
                if (!source.current) return;
                setTool("view");
                if (source.current.paused) void source.current.play().catch(() => setError("Could not play this video."));
                else source.current.pause();
              }}>▶</button>
              <button disabled={!media} aria-label="Previous frame" onClick={() => seek(frame - 1)}>‹</button>
              <button disabled={!media} aria-label="Next frame" onClick={() => seek(frame + 1)}>›</button>
              <span className="mono">{formatTime(frame * sourceFrameDuration)} / {formatTime(media?.duration ?? 0)}</span>
              {media && <span className="muted file-name" title={media.name}>{media.name}</span>}
              {media && <button disabled={jobsBusy} onClick={() => {
                if (window.confirm("Remove the local copy and its CleanFrame jobs and exports? Your original file stays on disk.")) {
                  void run(async () => {
                    await api(`/api/videos/${media.id}`, "DELETE");
                    setMedia(null); setTrack([]); setJob(null); setNotice(""); setFrame(0); setRange(null); invalidate();
                    setHistory(await api<Job[]>("/api/jobs"));
                  });
                }
              }}>Remove copy</button>}
            </div>
          </section>
          <section className="panel timeline">
            <div className="panel-head"><h2>Watermark track</h2><button disabled={!unresolved.length} onClick={nextFlag}>Next flagged range</button></div>
            <div className="track-info"><span><i className="dot found" /> Proposed</span><span><i className="dot flagged" /> Review</span>
              <span><i className="dot absent" /> Missing</span><span className="mono">Frame {frame}</span></div>
            <div className="track-strip" onClick={(e) => {
              if (media) { const rect = e.currentTarget.getBoundingClientRect(); seek((e.clientX - rect.left) / rect.width * (media.frames - 1)); }
            }} aria-hidden="true">
              {media && track.map((item) => <i key={item.start} className={item.confidence} style={{
                left: `${100 * item.start / media.frames}%`, width: `${100 * (item.end - item.start) / media.frames}%`,
              }} />)}
            </div>
            <input type="range" aria-label="Timeline frame" min={0} max={Math.max(1, (media?.frames ?? 1) - 1)} value={frame}
              disabled={!media} onChange={(e) => seek(Number(e.target.value))} />
            {notice && <p className="track-notice" role="status">{notice}</p>}
          </section>
        </div>
        <aside className="right" aria-label="Restoration controls">
          <section className="panel control">
            <div className="panel-head"><h2>Restoration</h2></div>
            <label>Method<select value={mode} disabled={jobsBusy} onChange={(e) => {
              const next = e.target.value as Mode; setMode(next);
              if (next === "lettering") setPadding(12);
              invalidate();
            }}>
              <option value="lettering">Remove lettering by strokes</option>
              {reconstructionReady && <option value="reconstruct">Reconstruct background (AI)</option>}
              <option value="flat">Fill solid background</option><option value="inpaint">Fast fill</option>
              <option value="inverse">Inverse blend with RGBA template</option>
            </select></label>
            {mode !== "inverse" && <label>Mask padding (pixels)<input type="number" min={0} max={64} value={padding}
              disabled={jobsBusy} onChange={(e) => { setPadding(Math.round(Math.min(64, Math.max(0, Number(e.target.value))))); invalidate(); }} />
              <span className="small muted">{mode === "lettering" ? "The outer outline lets partly selected letters be removed completely."
                : "The outer outline includes nearby edges. Brush masks follow your strokes."}</span></label>}
            {mode === "lettering" && <p className="small muted">CleanFrame detects light or dark lettering in your selection and repairs the strokes.</p>}
            {mode === "reconstruct" && <p className="small muted">Works locally. Moving backgrounds can take longer to reconstruct.</p>}
            {mode === "flat" && <p className="small muted">Use for text on a mostly solid panel. Keep its border outside the mask.</p>}
            {mode === "inverse" && <>
              <label>RGBA template<input type="file" accept=".png,.exr" disabled={jobsBusy} onChange={(e) => {
                const file = e.target.files?.[0]; if (!file) return;
                void run(async () => { const data = new FormData(); data.append("file", file); setTemplate(await api<Template>("/api/templates", "POST", data)); invalidate(); });
              }} /></label>
              {template && <span className="muted small">{template.name}</span>}
              <label>Compositing space<select value={space} disabled={jobsBusy} onChange={(e) => { setSpace(e.target.value as "encoded" | "linear"); invalidate(); }}>
                <option value="encoded">Encoded RGB</option><option value="linear">Linear RGB</option>
              </select></label>
            </>}
            <button className="wide" disabled={!media || jobsBusy} onClick={() => void run(async () => {
              invalidate(); setJob(await api<Job>("/api/jobs/analysis", "POST", { media_id: media?.id }));
            })}>Detect watermark</button>
            <div className="tool-list" aria-label="Mask tool">
              {(["view", "brush"] as const).map((name) => <button key={name} disabled={!canEdit || (name === "brush" && !span?.box)}
                aria-pressed={tool === name} onClick={() => { setTool(name); source.current?.pause(); }}>
                {name === "view" ? "View" : "Brush"}
              </button>)}
            </div>
            {tool === "brush" && <label>Brush radius <input type="number" min={1} max={120} value={radius}
              onChange={(e) => setRadius(Math.min(120, Math.max(1, Number(e.target.value))))} /></label>}
            {media && <details className="range-editor">
              <summary>Correct a frame range</summary>
              <div className="fields two">
                <label>Start frame<input type="number" min={0} max={media.frames - 1} value={selectedRange[0]}
                  onChange={(e) => setRange([Number(e.target.value), selectedRange[1]])} /></label>
                <label>End frame (exclusive)<input type="number" min={1} max={media.frames} value={selectedRange[1]}
                  onChange={(e) => setRange([selectedRange[0], Number(e.target.value)])} /></label>
              </div>
              <div className="fields two">
                {["X", "Y", "Width", "Height"].map((label, i) => <label key={label}>{label}<input type="number" value={manualBox[i]} min={i < 2 ? 0 : 1}
                  onChange={(e) => setManualBox(manualBox.map((v, index) => index === i ? Number(e.target.value) : v) as Box)} /></label>)}
              </div>
              <div className="field-actions">
                <button disabled={!canEdit} onClick={() => setRange(wholeClip)}>Whole video</button>
                <button disabled={!canEdit} onClick={() => { if (span?.box) setManualBox(span.box); else setRange([frame, media.frames]); }}>
                  {span?.box ? "Use current box" : "Start at playhead"}</button>
                <button disabled={!canEdit} onClick={() => setBox(manualBox)}>Apply box</button>
                <button disabled={!canEdit} onClick={() => replace(selectedRange, { box: null, strokes: [], confidence: "skip" })}>Skip range</button>
                {span?.strokes.length ? <button disabled={!canEdit} onClick={() => span.box && setBox(span.box)}>Clear brush</button> : null}
              </div>
            </details>}
          </section>
          <section className="panel control">
            <div className="panel-head"><h2>Preview and export</h2></div>
            <label>Export quality<select value={preset} disabled={jobsBusy} onChange={(e) => { setPreset(e.target.value as Preset); invalidate(); }}>
              <option value="balanced">Balanced · MP4</option><option value="maximum">Maximum quality · MP4</option>
              <option value="lossless">Lossless · MP4</option><option value="archive">Lossless archive · MKV</option>
            </select></label>
            {(preset === "lossless" || preset === "archive") && <p className="small muted">Preserves decoded pixels outside the repair. Files can be larger.</p>}
            {media && media.audio.length > 0 && <label>Audio<select value={audio} disabled={jobsBusy} onChange={(e) => { setAudio(e.target.value as "copy" | "convert"); invalidate(); }}>
              <option value="copy">Keep original streams</option><option value="convert">I approve conversion to AAC</option>
            </select></label>}
            <label>Preview length<select value={previewSeconds} disabled={jobsBusy} onChange={(e) => setPreviewSeconds(Number(e.target.value))}>
              {[3, 4, 5].map((seconds) => <option key={seconds} value={seconds}>{seconds} seconds from playhead</option>)}
            </select></label>
            <button className="wide" disabled={!canEdit || jobsBusy || !track.some((item) => item.box)} onClick={() => void run(async () => {
              invalidate();
              setPolarity("auto");
              setJob(await api<Job>("/api/jobs/preview", "POST", {
                ...settings(), lettering_polarity: "auto", start: frame, seconds: previewSeconds,
              }));
            })}>Generate preview</button>
            {preview && <label className="permit"><input type="checkbox" checked={approved} onChange={(e) => setApproved(e.target.checked)} />
              I reviewed and approve this track and preview</label>}
            <button className="primary wide" disabled={!preview || !approved || missing || jobsBusy} onClick={() => void run(async () => {
              setJob(await api<Job>("/api/jobs", "POST", { ...settings(), approved_preview: preview?.id }));
            })}>Export video</button>
            {preview && missing && <p className="small muted">Mark or skip missing ranges before exporting.</p>}
          </section>
        </aside>
      </section>
      {((loading && !selectedFile) || active) && <section className="panel status" aria-live="polite">
        {loading && !selectedFile && <p>Working locally…</p>}
        {active && <div className="job-progress"><p>{active.detail}</p><progress max={1} value={active.progress}>{active.progress}</progress>
          <button onClick={async () => {
            try { await api(`/api/jobs/${active.id}/cancel`, "POST"); } catch (problem) { setError((problem as Error).message); }
          }}>Cancel</button></div>}
      </section>}
      {preview && media && <section className="panel comparison">
        <div className="panel-head"><h2>Preview comparison</h2><a href={`/api/jobs/${preview.id}/report`}>Preview report ↓</a></div>
        <div className="comparison-grid">
          <div><h3>Original</h3><video ref={before} muted playsInline src={`/api/videos/${media.id}/playback`} onLoadedMetadata={resetCompare} /></div>
          <div><h3>Restored</h3><video ref={after} controls muted playsInline src={outputUrl(preview)} key={preview.id} onLoadedMetadata={resetCompare}
            onSeeking={followCompare} onTimeUpdate={followCompare} onPlay={() => { followCompare(); void before.current?.play().catch(() => {}); }}
            onPause={() => before.current?.pause()} onEnded={() => before.current?.pause()} /></div>
        </div>
      </section>}
      {exported && <section className="panel status export-results"><h2>Export verified</h2>
        <a className="primary link-button" href={`${outputUrl(exported)}?download=true`}>Download video ↓</a>
        <a href={`/api/jobs/${exported.id}/report`}>Quality report ↓</a>
      </section>}
      {history.length > 0 && <details className="panel history"><summary>Local job history</summary>
        {history.slice(0, 30).map((item) => <div className="history-item" key={item.id}><span>{item.kind} · {item.status}</span>
          {item.status === "complete" && item.kind === "preview" && <a href={`/?review=${item.id}`}>Open preview</a>}
          {item.status === "complete" && item.extension && <a href={`${outputUrl(item)}?download=true`}>Download</a>}
          {item.status === "complete" && item.extension && <a href={`/api/jobs/${item.id}/report`}>Report</a>}
          {!pending(item) && <button onClick={() => {
            if (window.confirm("Delete this local job and its output?")) void run(async () => {
              await api(`/api/jobs/${item.id}`, "DELETE");
              if (preview?.id === item.id) invalidate();
              if (exported?.id === item.id) setExported(null);
              setHistory(await api<Job[]>("/api/jobs"));
            });
          }}>Delete</button>}
        </div>)}
      </details>}
    </main>
  </>;
}
