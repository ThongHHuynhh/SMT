// Label tool: mark where each procedure step happens in a video.
import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as RPointerEvent } from "react";
import { api, errorText, type Procedure, type Segment, type Video } from "../api";
import { Timeline, useVideoTime, VideoSlot } from "../components/media";
import { Button, isTyping, SectionTitle, StatusLine, useConfirm, type Tone } from "../components/ui";
import { useDirty } from "../lib/dirty";
import { labelsDirty as isLabelsDirty, labelsKey, moveEdge, parseSeconds, segmentProblems, sortSegments } from "../lib/segments";
import { formatTime, labelColor, snapToFrame, timeToX, xToTime } from "../lib/timeline";

function slug(name: string, taken: Set<string>): string {
  const base = name.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 56) || "step";
  if (!taken.has(base)) return base;
  for (let i = 2; ; i++) if (!taken.has(`${base}-${i}`)) return `${base}-${i}`;
}

type Role = "demo" | "test";

/** Segment boundary in seconds: type and press Enter, or ↑/↓ to move one frame. */
function TimeInput({ value, fps, label, onCommit }: { value: number; fps: number; label: string; onCommit: (t: number) => void }) {
  const shown = value.toFixed(3);
  const [text, setText] = useState(shown);
  const cancelled = useRef(false);
  useEffect(() => setText(shown), [shown]);
  const commit = () => {
    if (cancelled.current) {
      cancelled.current = false;
      return setText(shown);
    }
    const t = parseSeconds(text);
    if (t !== null && t !== value) onCommit(t);
    setText(shown); // a clamped or rejected value shows the real boundary again
  };
  return (
    <input className="field h-6 w-full tabular-nums" inputMode="decimal" value={text} aria-label={label} title="Seconds · Enter to apply · ↑/↓ one frame"
      onClick={(e) => e.stopPropagation()}
      onChange={(e) => setText(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => {
        if (e.key === "Enter") e.currentTarget.blur();
        else if (e.key === "Escape") { cancelled.current = true; e.currentTarget.blur(); }
        else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
          e.preventDefault();
          onCommit(Math.max(0, snapToFrame(value, fps) + (e.key === "ArrowUp" ? 1 : -1) / fps));
        }
      }} />
  );
}

export function LabelPage() {
  const [videos, setVideos] = useState<Video[] | null>(null);
  const [videoId, setVideoId] = useState("");
  const [procedures, setProcedures] = useState<Procedure[] | null>(null);
  const [draft, setDraft] = useState<Procedure | null>(null); // procedure being edited/used
  const [savedProcJson, setSavedProcJson] = useState("");
  const [role, setRole] = useState<Role>("demo");
  const [segments, setSegments] = useState<Segment[]>([]);
  // Snapshot of the last saved/loaded labels, bound to its video; null json = none saved.
  const [savedLabels, setSavedLabels] = useState<{ video: string; json: string | null }>({ video: "", json: null });
  const [stepId, setStepId] = useState<string | null>(null);
  const [selSeg, setSelSeg] = useState<number | null>(null);
  const [pendingStart, setPendingStart] = useState<number | null>(null);
  const [newProc, setNewProc] = useState<string | null>(null);
  const [newStep, setNewStep] = useState("");
  const [status, setStatus] = useState<{ text: string; tone: Tone }>({ text: "", tone: "muted" });
  const [armed, confirm] = useConfirm();
  // A draft job and what the page showed when it was asked for (segments and procedure as JSON).
  const [drafting, setDrafting] = useState<{ job: string; video: string; procedure: string; segments: string } | null>(null);
  const [posting, setPosting] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);

  const video = videos?.find((v) => v.id === videoId);
  const { time, duration: metaDuration, playing } = useVideoTime(videoRef, videoId || null);
  const duration = metaDuration || video?.duration_s || 0;
  const fps = video?.fps ?? 30;

  const labelsJson = labelsKey(draft?.id ?? "", role, segments);
  const labelsUnsaved = Boolean(videoId) && savedLabels.video === videoId && isLabelsDirty(labelsJson, savedLabels.json, segments.length);
  const procDirty = draft !== null && JSON.stringify(draft) !== savedProcJson;
  useDirty("labels", labelsUnsaved, "labels");
  useDirty("procedure", procDirty, "procedure");
  // Mirrors for async completions: they act only if the user is still on the same video/procedure.
  const videoIdRef = useRef(videoId);
  videoIdRef.current = videoId;
  const draftIdRef = useRef(draft?.id);
  draftIdRef.current = draft?.id;
  const procJsonRef = useRef("");
  procJsonRef.current = JSON.stringify(draft);
  const segmentsRef = useRef(segments);
  segmentsRef.current = segments;

  useEffect(() => {
    api.videos().then((v) => { setVideos(v); if (v[0]) setVideoId((c) => c || v[0]!.id); }, (e) => { setVideos([]); setStatus({ text: `Videos: ${errorText(e)}`, tone: "danger" }); });
    api.procedures().then((p) => {
      setProcedures(p);
      if (p[0]) setDraft((d) => d ?? p[0]!);
      if (p[0]) setSavedProcJson((s) => s || JSON.stringify(p[0]));
    }, (e) => { setProcedures([]); setStatus({ text: `Procedures: ${errorText(e)}`, tone: "danger" }); });
  }, []);

  const pickProcedure = useCallback((p: Procedure | null) => {
    setDraft(p);
    setSavedProcJson(p ? JSON.stringify(p) : "");
    setStepId(p?.steps[0]?.id ?? null);
  }, []);

  // Load labels when the video changes; select their procedure once both are loaded.
  const wantProc = useRef<string | null>(null);
  useEffect(() => {
    setSegments([]);
    setSelSeg(null);
    setPendingStart(null);
    setSavedLabels({ video: videoId, json: null });
    if (!videoId) return;
    let live = true;
    api.labels(videoId).then((l) => {
      if (!live || !l) return;
      wantProc.current = l.procedure_id;
      setRole(l.role);
      setSegments((cur) => (cur.length ? cur : sortSegments(l.segments)));
      setSavedLabels({ video: videoId, json: labelsKey(l.procedure_id, l.role, l.segments) });
      setLabelsTick((n) => n + 1);
    }, (e) => setStatus({ text: `Labels: ${errorText(e)}`, tone: "danger" }));
    return () => { live = false; };
  }, [videoId]);
  const [labelsTick, setLabelsTick] = useState(0);
  useEffect(() => {
    const id = wantProc.current;
    if (id === null || procedures === null) return;
    wantProc.current = null;
    const p = procedures.find((x) => x.id === id);
    if (p) pickProcedure(p);
    else setStatus({ text: `Labels use unknown procedure ${id}`, tone: "warn" });
  }, [labelsTick, procedures, pickProcedure]);

  useEffect(() => {
    if (draft && (stepId === null || !draft.steps.some((s) => s.id === stepId))) setStepId(draft.steps[0]?.id ?? null);
  }, [draft, stepId]);

  const stepIds = useMemo(() => new Set(draft?.steps.map((s) => s.id) ?? []), [draft]);
  const problems = useMemo(() => segmentProblems(segments, duration, stepIds), [segments, duration, stepIds]);
  const stepName = (id: string) => draft?.steps.find((s) => s.id === id)?.name ?? id;

  // ---- playback
  const seek = (t: number) => { if (videoRef.current) videoRef.current.currentTime = Math.max(0, Math.min(duration || t, t)); };
  const frameStep = (n: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    seek(snapToFrame(v.currentTime, fps) + n / fps);
  };
  const togglePlay = () => { const v = videoRef.current; if (v) void (v.paused ? v.play() : v.pause()); };

  // ---- segments
  const markStart = () => setPendingStart(snapToFrame(videoRef.current?.currentTime ?? time, fps));
  const markEnd = () => {
    if (pendingStart === null) return setStatus({ text: "Mark a start first ([)", tone: "warn" });
    if (!stepId) return setStatus({ text: "Select a step", tone: "warn" });
    const now = snapToFrame(videoRef.current?.currentTime ?? time, fps);
    const [a, b] = [Math.min(pendingStart, now), Math.max(pendingStart, now)];
    if (b - a < 1 / fps / 2) return setStatus({ text: "Segment is empty", tone: "warn" });
    const next = sortSegments([...segments, { step_id: stepId, start_s: a, end_s: b }]);
    setSegments(next);
    setSelSeg(next.findIndex((s) => s.start_s === a && s.end_s === b && s.step_id === stepId));
    setPendingStart(null);
  };
  const deleteSeg = (i: number | null) => {
    if (i === null) return;
    setSegments((s) => s.filter((_, j) => j !== i));
    setSelSeg(null);
  };

  const keyHandler = useRef<(e: KeyboardEvent) => void>(() => {});
  keyHandler.current = (e: KeyboardEvent) => {
    if (isTyping(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "[") { e.preventDefault(); markStart(); }
    else if (e.key === "]") { e.preventDefault(); markEnd(); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); frameStep(-1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); frameStep(1); }
    else if (e.key === "Delete") { e.preventDefault(); deleteSeg(selSeg); }
  };
  useEffect(() => {
    const h = (e: KeyboardEvent) => keyHandler.current(e);
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, []);

  // Drag a segment edge: pointer capture on the handle, time from the lane's box.
  const dragEdge = (i: number, edge: "start" | "end") => (e: RPointerEvent<HTMLDivElement>) => {
    e.stopPropagation();
    e.preventDefault();
    const lane = e.currentTarget.closest("[data-testid^='lane-']");
    if (!lane) return;
    const handle = e.currentTarget;
    handle.setPointerCapture(e.pointerId);
    setSelSeg(i);
    const move = (ev: PointerEvent) => {
      const rect = lane.getBoundingClientRect();
      const t = snapToFrame(xToTime(ev.clientX - rect.left, duration, rect.width), fps);
      setSegments((s) => moveEdge(s, i, edge, t, duration, 1 / fps));
    };
    const up = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      handle.removeEventListener("pointercancel", up);
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
    handle.addEventListener("pointercancel", up);
  };

  const segLane = {
    key: "segments", label: "segments", title: "Drag edges to adjust; click to select", height: 44,
    render: (w: number, h: number) => (
      <>
        {segments.map((s, i) => {
          const x0 = timeToX(s.start_s, duration, w);
          const x1 = timeToX(s.end_s, duration, w);
          return (
            <div key={i} data-testid="segment" className={`absolute top-1.5 rounded-md ${selSeg === i ? "ring-2 ring-fg" : ""}`}
              style={{ left: x0, width: Math.max(2, x1 - x0), height: h - 12, background: labelColor(s.step_id), zIndex: selSeg === i ? 2 : 1 }}
              title={`${stepName(s.step_id)} ${formatTime(s.start_s)}–${formatTime(s.end_s)}`}
              onClick={(e) => { e.stopPropagation(); setSelSeg(i); }}>
              {x1 - x0 > 50 && <span className="pointer-events-none absolute inset-x-2 truncate text-[10px] leading-8 text-white">{stepName(s.step_id)}</span>}
              <div className="absolute inset-y-0 left-0 w-1.5 cursor-ew-resize" onPointerDown={dragEdge(i, "start")} onClick={(e) => e.stopPropagation()} aria-label="Drag start" />
              <div className="absolute inset-y-0 right-0 w-1.5 cursor-ew-resize" onPointerDown={dragEdge(i, "end")} onClick={(e) => e.stopPropagation()} aria-label="Drag end" />
            </div>
          );
        })}
        {pendingStart !== null && <div className="pointer-events-none absolute top-0 border-l-2 border-dashed border-ok" style={{ left: timeToX(pendingStart, duration, w), height: h }} title="Start mark" />}
      </>
    ),
  };

  // ---- procedures
  const editDraft = (fn: (p: Procedure) => Procedure) => setDraft((d) => (d ? fn(d) : d));
  const createProcedure = (name: string) => {
    if (!name.trim()) return;
    const id = slug(name, new Set(procedures?.map((p) => p.id) ?? []));
    setDraft({ id, name: name.trim(), description: "", steps: [] });
    setSavedProcJson("");
    setNewProc(null);
  };
  const addStep = () => {
    if (!draft || !newStep.trim()) return;
    const id = slug(newStep, stepIds);
    editDraft((p) => ({ ...p, steps: [...p.steps, { id, name: newStep.trim(), description: "" }] }));
    setStepId(id);
    setNewStep("");
  };
  const saveProcedure = async () => {
    if (!draft) return;
    const sent = draft;
    try {
      const p = await api.saveProcedure(sent);
      setProcedures((list) => [...(list ?? []).filter((x) => x.id !== p.id), p].sort((a, b) => a.name.localeCompare(b.name)));
      // Mark what was sent as saved; edits made meanwhile stay unsaved. Skip if another procedure is open.
      if (draftIdRef.current === sent.id) setSavedProcJson(JSON.stringify(sent));
      setStatus({ text: `Saved procedure ${p.name}`, tone: "ok" });
    } catch (e) {
      setStatus({ text: `Procedure: ${errorText(e)}`, tone: "danger" });
    }
  };
  const deleteProcedure = async () => {
    if (!draft) return;
    if (!savedProcJson) return pickProcedure(procedures?.[0] ?? null);
    const gone = draft;
    try {
      await api.deleteProcedure(gone.id);
      const rest = (procedures ?? []).filter((p) => p.id !== gone.id);
      setProcedures((list) => (list ?? []).filter((p) => p.id !== gone.id));
      if (draftIdRef.current === gone.id) pickProcedure(rest[0] ?? null);
      setStatus({ text: `Deleted procedure ${gone.name}`, tone: "muted" });
    } catch (e) {
      setStatus({ text: `Procedure: ${errorText(e)}`, tone: "danger" });
    }
  };

  const saveLabels = async () => {
    if (!videoId || !draft) return;
    const sentVideo = videoId;
    const sent = { video_id: sentVideo, procedure_id: draft.id, role, segments: sortSegments(segments) };
    try {
      const l = await api.saveLabels(sentVideo, sent);
      // Only the snapshot changes: segments edited during the save stay as they are (and unsaved).
      setSavedLabels((cur) => (cur.video === sentVideo ? { video: sentVideo, json: labelsKey(sent.procedure_id, sent.role, sent.segments) } : cur));
      const where = videoIdRef.current === sentVideo ? "" : ` to ${videos?.find((v) => v.id === sentVideo)?.name ?? sentVideo}`;
      setStatus({ text: `Saved ${l.segments.length} segments${where}`, tone: "ok" });
    } catch (e) {
      setStatus({ text: `Labels not saved · ${errorText(e)}`, tone: "danger" });
    }
  };

  // ---- draft labels (F4): a vision model proposes segments; they load unsaved for review.
  useEffect(() => {
    if (!drafting) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const poll = async () => {
      let job;
      try {
        job = await api.learningJob(drafting.job);
      } catch (e) {
        if (!live) return;
        setStatus({ text: `Draft: ${errorText(e)}`, tone: "danger" });
        return setDrafting(null);
      }
      if (!live) return;
      if (job.status === "queued" || job.status === "running") {
        setStatus({ text: job.status === "queued" ? "Draft queued" : `Drafting ${Math.round(job.progress * 100)}%`, tone: "muted" });
        timer = setTimeout(() => void poll(), 1000);
        return;
      }
      setDrafting(null);
      if (job.status !== "done") return setStatus({ text: job.status === "cancelled" ? "Draft stopped" : `Draft failed · ${job.error ?? ""}`, tone: job.status === "cancelled" ? "muted" : "danger" });
      if (videoIdRef.current !== drafting.video || procJsonRef.current !== drafting.procedure) return setStatus({ text: "Draft ignored: video or procedure changed", tone: "warn" });
      if (JSON.stringify(segmentsRef.current) !== drafting.segments && !window.confirm("Segments changed while drafting. Replace them with the draft?")) return setStatus({ text: "Draft not loaded", tone: "muted" });
      const found = sortSegments(job.result?.segments ?? []);
      setSegments(found);
      setSelSeg(null);
      setPendingStart(null);
      const unreadable = job.result?.unreadable ?? 0;
      setStatus({ text: `Draft: ${found.length} segments${unreadable ? ` · ${unreadable} of ${job.result?.samples ?? 0} frames unreadable` : ""} · review, then save`, tone: "ok" });
    };
    void poll();
    return () => { live = false; clearTimeout(timer); };
  }, [drafting]);

  const postingRef = useRef(false);
  const startDraft = async () => {
    if (!videoId || !draft || postingRef.current || drafting) return;
    const req = { video_id: videoId, procedure_id: draft.id };
    const shown = { video: videoId, procedure: JSON.stringify(draft), segments: JSON.stringify(segments) };
    postingRef.current = true;
    setPosting(true);
    try {
      const job = await api.draftLabels(req);
      setDrafting({ job: job.id, ...shown });
    } catch (e) {
      setStatus({ text: `Draft: ${errorText(e)}`, tone: "danger" });
    } finally {
      postingRef.current = false;
      setPosting(false);
    }
  };
  const stopDraft = async () => {
    if (!drafting) return;
    try {
      await api.cancelJob(drafting.job);
    } catch (e) {
      setStatus({ text: `Draft: ${errorText(e)}`, tone: "danger" });
    }
  };

  const changeVideo = (id: string) => {
    if (labelsUnsaved && !window.confirm("Discard unsaved labels?")) return;
    setVideoId(id);
  };
  const changeProcedure = (id: string) => {
    if (procDirty && !window.confirm("Discard procedure changes?")) return;
    pickProcedure(procedures?.find((p) => p.id === id) ?? null);
  };

  return (
    <>
      <div className="grid min-h-0 flex-1 grid-cols-[280px_minmax(0,1fr)]">
        <aside className="flex min-h-0 flex-col border-r border-line bg-panel" data-testid="label-left">
          <SectionTitle>Video</SectionTitle>
          <div className="flex gap-2 px-3 pb-2">
            <select className="field flex-1" value={videoId} aria-label="Video" onChange={(e) => changeVideo(e.target.value)} disabled={!videos?.length}>
              {!videos?.length && <option value="">{videos === null ? "Loading…" : "No videos"}</option>}
              {videos?.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}
            </select>
            <select className="field w-20" value={role} aria-label="Role" title="demo teaches; test only measures accuracy" onChange={(e) => setRole(e.target.value as Role)}>
              <option value="demo">demo</option>
              <option value="test">test</option>
            </select>
          </div>
          <SectionTitle right={<Button small variant="ghost" title="New procedure" aria-label="New procedure" onClick={() => setNewProc(newProc === null ? "" : null)}>+</Button>}>
            Procedure{procDirty && <span className="text-warn" title="Unsaved procedure"> ●</span>}
          </SectionTitle>
          <div className="flex gap-2 px-3 pb-2">
            {newProc !== null ? (
              <input autoFocus className="field flex-1" placeholder="Name" aria-label="New procedure name" value={newProc} title="Enter to create"
                onChange={(e) => setNewProc(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") createProcedure(newProc); if (e.key === "Escape") setNewProc(null); }} />
            ) : (
              <select className="field flex-1" value={draft?.id ?? ""} aria-label="Procedure" onChange={(e) => changeProcedure(e.target.value)} disabled={!procedures?.length && !draft}>
                {!procedures?.length && !draft && <option value="">{procedures === null ? "Loading…" : "No procedures"}</option>}
                {draft && !procedures?.some((p) => p.id === draft.id) && <option value={draft.id}>{draft.name} (new)</option>}
                {procedures?.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
              </select>
            )}
          </div>
          <div className="min-h-0 flex-1 overflow-y-auto" data-testid="steps">
            {draft?.steps.length === 0 && <div className="px-3 text-muted">No steps</div>}
            {draft?.steps.map((s) => (
              <div key={s.id} className={`mx-2 mb-1 flex h-8 items-center gap-2 rounded-md px-2 ${s.id === stepId ? "bg-raised ring-1 ring-accent" : ""}`} onClick={() => setStepId(s.id)}>
                <input type="radio" name="step" checked={s.id === stepId} onChange={() => setStepId(s.id)} aria-label={`Select ${s.name}`} className="accent-[var(--accent)]" />
                <span className="inline-block h-3 w-3 shrink-0 rounded-sm" style={{ background: labelColor(s.id) }} />
                <input className="field h-6 flex-1" defaultValue={s.name} key={s.name} title={`id: ${s.id}`} aria-label="Step name"
                  onBlur={(e) => { const name = e.target.value.trim(); if (name && name !== s.name) editDraft((p) => ({ ...p, steps: p.steps.map((x) => (x.id === s.id ? { ...x, name } : x)) })); }} />
                <button type="button" className="h-6 w-6 shrink-0 rounded-full text-muted hover:bg-panel hover:text-danger" title="Remove step" aria-label={`Remove ${s.name}`}
                  onClick={(e) => { e.stopPropagation(); editDraft((p) => ({ ...p, steps: p.steps.filter((x) => x.id !== s.id) })); }}>×</button>
              </div>
            ))}
            {draft && (
              <div className="mx-2 flex gap-2 px-2 pt-1">
                <input className="field flex-1" placeholder="New step" value={newStep} aria-label="New step name" onChange={(e) => setNewStep(e.target.value)} onKeyDown={(e) => e.key === "Enter" && addStep()} />
                <Button onClick={addStep} disabled={!newStep.trim()}>Add</Button>
              </div>
            )}
          </div>
          <div className="flex gap-2 border-t border-line p-3">
            <Button className="flex-1" disabled={!procDirty} onClick={() => void saveProcedure()} title="Save procedure and steps">Save procedure</Button>
            <Button variant="danger" className="w-20" disabled={!draft} onClick={() => confirm("proc", () => void deleteProcedure())}>{armed === "proc" ? "Confirm" : "Delete"}</Button>
          </div>
        </aside>
        <section className="flex min-h-0 flex-col gap-3 overflow-y-auto p-3" data-testid="label-main">
          <VideoSlot videoRef={videoRef} src={videoId ? api.videoFileUrl(videoId) : null} empty={videos === null ? "Loading…" : "No videos"} />
          <div className="flex h-8 shrink-0 items-center gap-2" data-testid="label-controls">
            <div className="inline-flex overflow-hidden rounded-lg border border-line">
              <button type="button" className="h-7 w-9 hover:bg-raised" onClick={() => frameStep(-1)} title="Back 1 frame (←)" aria-label="Back 1 frame">◀︎</button>
              <button type="button" className="h-7 w-12 border-x border-line hover:bg-raised" onClick={togglePlay} title="Play/pause (Space)" aria-label="Play or pause">{playing ? "❚❚" : "▶"}</button>
              <button type="button" className="h-7 w-9 hover:bg-raised" onClick={() => frameStep(1)} title="Forward 1 frame (→)" aria-label="Forward 1 frame">▶︎</button>
            </div>
            <span className="w-28 text-xs text-muted tabular-nums" title={`${fps} fps`}>{formatTime(time)} · f{Math.round(time * fps)}</span>
            <div className="inline-flex overflow-hidden rounded-lg border border-line">
              <button type="button" className={`h-7 w-16 hover:bg-raised ${pendingStart !== null ? "text-ok" : ""}`} onClick={markStart} title="Mark start at current time ([)">Start [</button>
              <button type="button" className="h-7 w-16 border-l border-line hover:bg-raised disabled:opacity-45" disabled={pendingStart === null || !stepId} onClick={markEnd} title="End segment for the selected step (])">End ]</button>
            </div>
            <Button variant="danger" className="w-16" disabled={selSeg === null} onClick={() => deleteSeg(selSeg)} title="Delete selected segment (Delete)">Delete</Button>
            <span className={`min-w-0 flex-1 truncate text-xs ${problems.length ? "text-warn" : "text-muted"}`} title={problems.join("\n")}>
              {problems.length ? `${problems.length} problem${problems.length > 1 ? "s" : ""}: ${problems[0]}` : ""}
            </span>
            <Button className="w-24" disabled={posting || (!drafting && (!videoId || !draft || procDirty || !savedProcJson))}
              onClick={() => drafting ? void stopDraft() : segments.length ? confirm("draft", () => void startDraft()) : void startDraft()}
              title={drafting ? "Stop drafting" : procDirty || !savedProcJson ? "Save the procedure first" : "Let a vision model propose segments (replaces the list; nothing is saved)"}>
              {drafting ? "Stop" : armed === "draft" ? "Replace?" : "Draft"}
            </Button>
            <Button variant="primary" className="w-28" disabled={!videoId || !draft || procDirty || !savedProcJson || !labelsUnsaved}
              onClick={() => void saveLabels()} title={procDirty || !savedProcJson ? "Save the procedure first" : "Save labels"}>Save labels{labelsUnsaved ? " ●" : ""}</Button>
          </div>
          <Timeline duration={duration} time={time} onSeek={seek} lanes={[segLane]} />
          <div className="rounded-lg border border-line bg-panel" data-testid="segment-list">
            <table className="w-full table-fixed text-xs">
              <thead className="text-left text-muted">
                <tr className="h-7 border-b border-line">
                  <th className="w-10 px-2">#</th><th className="px-2">Step</th><th className="w-24 px-2">Start</th><th className="w-24 px-2">End</th><th className="w-12" />
                </tr>
              </thead>
              <tbody>
                {segments.length === 0 && <tr className="h-8"><td colSpan={5} className="px-2 text-muted">No segments</td></tr>}
                {segments.map((s, i) => (
                  <tr key={i} className={`h-8 cursor-pointer border-b border-line last:border-0 ${selSeg === i ? "bg-raised" : ""}`} onClick={() => { setSelSeg(i); seek(s.start_s); }}>
                    <td className="px-2">{i + 1}</td>
                    <td className="px-2">
                      <select className="field h-6 w-full" value={s.step_id} aria-label="Segment step" onClick={(e) => e.stopPropagation()}
                        onChange={(e) => { const v = e.target.value; setSegments((list) => list.map((x, j) => (j === i ? { ...x, step_id: v } : x))); }}>
                        {!stepIds.has(s.step_id) && <option value={s.step_id}>{s.step_id} (unknown)</option>}
                        {draft?.steps.map((st) => <option key={st.id} value={st.id}>{st.name}</option>)}
                      </select>
                    </td>
                    <td className="px-2"><TimeInput value={s.start_s} fps={fps} label={`Segment ${i + 1} start`} onCommit={(t) => setSegments((list) => moveEdge(list, i, "start", t, duration, 1 / fps))} /></td>
                    <td className="px-2"><TimeInput value={s.end_s} fps={fps} label={`Segment ${i + 1} end`} onCommit={(t) => setSegments((list) => moveEdge(list, i, "end", t, duration, 1 / fps))} /></td>
                    <td className="px-1"><Button small variant="ghost" aria-label={`Delete segment ${i + 1}`} title="Delete" onClick={(e) => { e.stopPropagation(); deleteSeg(i); }}>×</Button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}
