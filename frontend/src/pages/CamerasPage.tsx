// Cameras of this PC (Devices) and the stations they belong to (Stations). Devices also opens
// and closes cameras: Live and the editor's test run only read cameras open here (Live opens
// the ones it needs when it starts).
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, ApiError, errorText, type CameraSetup, type OpenCamera, type SetupCamera } from "../api";
import { PageBar } from "../components/subtabs";
import { Button, Empty, fmtDate, StatusLine, useConfirm, type Tone } from "../components/ui";
import { deviceRows, STATE_LABEL, suggestId, type DeviceRow } from "../lib/cameraRows";

type Status = { text: string; tone: Tone };
const TONE_CLASS = { ok: "text-ok", warn: "text-warn", danger: "text-danger", muted: "text-muted" } as const;
const NAME_RE = /^[A-Za-z0-9_-]{1,64}$/;

/** The setup and one way to change it: every change returns the whole new setup. The server
 * keeps the last scan in memory only, so a page that finds none scans once by itself. */
function useSetup() {
  const [setup, setSetup] = useState<CameraSetup | null>(null);
  const [status, setStatus] = useState<Status>({ text: "", tone: "muted" });
  const [scanning, setScanning] = useState(false);
  const run = useCallback(async (what: string, change: () => Promise<CameraSetup>, done?: string) => {
    try {
      setSetup(await change());
      setStatus({ text: done ?? "", tone: done ? "ok" : "muted" });
      return true;
    } catch (e) {
      setStatus({ text: `${what}: ${errorText(e)}`, tone: "danger" });
      return false;
    }
  }, []);
  const scan = useCallback(async () => {
    setScanning(true);
    setStatus({ text: "Scanning USB cameras…", tone: "muted" });
    await run("Scan", api.scanCameras, "Scan done");
    setScanning(false);
  }, [run]);
  useEffect(() => {
    void (async () => {
      try {
        const s = await api.cameraSetup();
        setSetup(s);
        if (s.scan === null) await scan();
      } catch (e) {
        setSetup({ cameras: [], stations: [], scan: null });
        setStatus({ text: `Cameras: ${errorText(e)}`, tone: "danger" });
      }
    })();
  }, [scan]);
  return { setup, status, setStatus, run, scan, scanning };
}

const USER_LABEL: Record<string, string> = { live: "Live", editor: "editor run" };

/** The state, with what an open camera is doing in the tooltip. */
function StateCell({ row }: { row: DeviceRow }) {
  const s = STATE_LABEL[row.state];
  const o = row.open;
  const tip = o
    ? [s.tip, o.users.length ? `Used by ${o.users.map((u) => USER_LABEL[u] ?? u).join(", ")}` : "Not used", o.fps ? `${o.fps} fps` : "", o.error ?? ""].filter(Boolean).join("\n")
    : s.tip;
  return <span className={TONE_CLASS[s.tone]} title={tip}>{s.text}</span>;
}

const OPEN_POLL_MS = 2000;

/** Cameras open now, polled while the page is visible. */
function useOpenCameras() {
  const [open, setOpen] = useState<OpenCamera[]>([]);
  useEffect(() => {
    const ctl = new AbortController();
    const load = async () => {
      if (document.hidden) return;
      try {
        setOpen(await api.openCameras(ctl.signal));
      } catch {
        // the next poll tries again; actions report their own errors
      }
    };
    void load();
    const timer = setInterval(() => void load(), OPEN_POLL_MS);
    return () => { ctl.abort(); clearInterval(timer); };
  }, []);
  return [open, setOpen] as const;
}

const REFRESH_MS: Record<string, number | null> = { live: 1000, stream: 30_000, scan: null, video: null };
const KIND_TIP: Record<string, string> = { live: "Live picture", scan: "Picture from the last scan", video: "Picture from the video", stream: "Picture from the stream" };

/** A camera's raw picture in a fixed 96x54 box: live while the camera is open, otherwise the
 * last scan's (USB), the video's or the stream's. `version` changes when a new scan may have one. */
function CameraThumb({ source, version }: { source: string; version: string }) {
  const [shot, setShot] = useState<{ url: string; tip: string } | null>(null);
  const [missing, setMissing] = useState("");
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    const ctl = new AbortController();
    const load = async () => {
      try {
        const p = await api.cameraPicture(source, ctl.signal);
        const url = URL.createObjectURL(p.blob);
        setShot({ url, tip: `${KIND_TIP[p.kind] ?? "Picture"} · ${new Date(p.at * 1000).toLocaleTimeString()}` });
        setMissing("");
        const every = REFRESH_MS[p.kind];
        if (every && !document.hidden) timer = setTimeout(() => void load(), every);
      } catch (e) {
        if (ctl.signal.aborted) return;
        setShot(null);
        setMissing(e instanceof ApiError && e.status === 404 ? e.message : errorText(e));
      }
    };
    void load();
    return () => { ctl.abort(); clearTimeout(timer); };
  }, [source, version]);
  useEffect(() => () => { if (shot) URL.revokeObjectURL(shot.url); }, [shot]); // the previous picture, once replaced
  return (
    <div className="flex h-[54px] w-24 items-center justify-center overflow-hidden rounded-md border border-line bg-black/80 text-[10px] text-muted" title={shot?.tip ?? missing} data-testid={`thumb-${source}`}>
      {shot ? <img src={shot.url} alt="" className="h-full w-full object-contain" /> : "—"}
    </div>
  );
}

function NameInput({ value, onCommit, label }: { value: string; onCommit: (v: string) => void; label: string }) {
  const [text, setText] = useState(value);
  useEffect(() => setText(value), [value]);
  return (
    <input className="field h-7 w-full" value={text} placeholder="—" aria-label={label} title="Display name; Enter to save" maxLength={80}
      onChange={(e) => setText(e.target.value)} onBlur={() => text !== value && onCommit(text)}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
  );
}

export function DevicesPage() {
  const { setup, status, setStatus, run, scan, scanning } = useSetup();
  const [open, setOpen] = useOpenCameras();
  const [toggling, setToggling] = useState<string | null>(null);
  const [showVideos, setShowVideos] = useState(false);
  const [stream, setStream] = useState<{ id: string; url: string } | null>(null);
  const [armed, confirm] = useConfirm();

  const rows = useMemo(() => (setup ? deviceRows(setup, open) : []), [setup, open]);
  const toggle = async (r: DeviceRow) => {
    const name = r.camera?.id ?? r.label;
    setToggling(r.source);
    try {
      setOpen(r.open ? await api.closeCamera(r.source) : await api.openCamera(r.source, r.camera?.max_side ?? 960));
      setStatus({ text: `${r.open ? "Closed" : "Opened"} ${name}`, tone: "ok" });
    } catch (e) {
      setStatus({ text: `${r.open ? "Close" : "Open"} ${name}: ${errorText(e)}`, tone: "danger" });
    }
    setToggling(null);
  };
  const shown = rows.filter((r) => r.camera || r.open || r.kind !== "video");
  const videos = rows.filter((r) => !r.camera && !r.open && r.kind === "video");
  const taken = setup?.cameras.map((c) => c.id) ?? [];

  const save = (c: SetupCamera, done?: string) => run(`Save ${c.id}`, () => api.putCamera(c), done);
  const add = (r: DeviceRow) => {
    const id = suggestId(r, taken);
    void save({ id, name: r.kind === "video" ? r.label : "", source: r.source, max_side: 960, station: null }, `Added ${id}`);
  };
  const streamProblem = stream && (!NAME_RE.test(stream.id) ? "Name: letters, digits, - and _"
    : taken.some((t) => t.toLowerCase() === stream.id.toLowerCase()) ? `${stream.id} exists`
      : !/^(rtsps?|https?):\/\/\S+$/.test(stream.url) ? "rtsp:// or http(s):// address" : null);
  const addStream = async () => {
    if (!stream || streamProblem) return;
    if (await save({ id: stream.id, name: "", source: stream.url, max_side: 960, station: null }, `Added ${stream.id}`)) setStream(null);
  };

  const scanInfo = setup?.scan;
  const scanTip = scanInfo?.providers.map((p) => `${p.name}: ${p.status === "ok" ? `${p.count} found` : p.message} · ${p.duration_ms} ms`).join("\n") ?? "";

  const row = (r: DeviceRow) => (
    <tr key={r.source} className="h-16 border-b border-line" data-testid={`device-${r.camera?.id ?? r.source}`}>
      <td className="px-2"><CameraThumb source={r.source} version={`${scanInfo?.scanned_at ?? ""}|${r.state}`} /></td>
      <td className="truncate px-2 font-medium" title={r.camera?.id ?? "Not set up"}>{r.camera?.id ?? <span className="text-muted">—</span>}</td>
      <td className="px-2">{r.camera ? <NameInput value={r.camera.name} label={`${r.camera.id} name`} onCommit={(name) => void save({ ...r.camera!, name })} /> : <span className="truncate text-muted">{r.label}</span>}</td>
      <td className="truncate px-2 font-mono text-xs" title={r.source}>{r.source}</td>
      <td className="px-2 text-muted">{r.open?.size ? `${r.open.size[0]}x${r.open.size[1]}` : r.found?.width ? `${r.found.width}x${r.found.height}` : "—"}</td>
      <td className="px-2"><StateCell row={r} /></td>
      <td className="px-2">
        <Button small className="w-20" disabled={toggling === r.source} data-testid={`toggle-${r.camera?.id ?? r.source}`}
          title={r.open ? (r.open.users.length ? `Used by ${r.open.users.map((u) => USER_LABEL[u] ?? u).join(", ")}: stop it first` : "Close the camera") : "Open the camera for Live and the editor's test run"}
          onClick={() => void toggle(r)}>
          {r.open ? "Close" : "Open"}
        </Button>
      </td>
      <td className="px-2">
        {r.camera && (
          <select className="field h-7 w-full" value={r.camera.station ?? ""} aria-label={`${r.camera.id} station`} title="Station this camera belongs to"
            onChange={(e) => void save({ ...r.camera!, station: e.target.value || null }, e.target.value ? `${r.camera!.id} → ${e.target.value}` : `${r.camera!.id}: no station`)}>
            <option value="">—</option>
            {setup?.stations.map((s) => <option key={s.id} value={s.id}>{s.name || s.id}</option>)}
          </select>
        )}
      </td>
      <td className="px-2 text-right">
        {r.camera ? (
          <Button small variant="danger" className="w-20" title="Remove this camera (the device stays)"
            onClick={() => confirm(`rm-${r.camera!.id}`, () => void run(`Remove ${r.camera!.id}`, () => api.deleteCamera(r.camera!.id), `Removed ${r.camera!.id}`))}>
            {armed === `rm-${r.camera.id}` ? "Confirm" : "Remove"}
          </Button>
        ) : (
          <Button small variant="primary" className="w-20" title={`Set up as ${suggestId(r, taken)}`} onClick={() => add(r)}>Add</Button>
        )}
      </td>
    </tr>
  );

  return (
    <>
      <PageBar>
        <Button className="w-28" disabled={scanning} onClick={() => void scan()} title="Look for USB cameras and list library videos; an open camera is not touched">
          {scanning ? "Scanning…" : "Scan"}
        </Button>
        <span className="truncate text-xs text-muted" title={scanTip} data-testid="scan-info">
          {scanInfo ? `Scanned ${fmtDate(scanInfo.scanned_at)}` : setup ? "Not scanned" : ""}
        </span>
        <div className="flex-1" />
        <Button onClick={() => setStream(stream ? null : { id: "", url: "" })} title="Add an rtsp:// or http(s):// camera">Add stream</Button>
      </PageBar>
      <div className="min-h-0 flex-1 overflow-y-auto bg-panel" data-testid="devices">
        <table className="w-full table-fixed text-sm">
          <thead className="sticky top-0 z-10 bg-panel text-left text-xs text-muted">
            <tr className="h-8 border-b border-line">
              <th className="w-28 px-2" title="Raw picture: live while the camera is open, otherwise from the last scan">Picture</th>
              <th className="w-40 px-2" title="Name a station and workflow use">Camera</th>
              <th className="w-56 px-2">Name</th>
              <th className="px-2">Source</th>
              <th className="w-28 px-2" title="Picture size: open now, or at the last scan">Size</th>
              <th className="w-24 px-2">State</th>
              <th className="w-24 px-2" />
              <th className="w-48 px-2">Station</th>
              <th className="w-28 px-2" />
            </tr>
          </thead>
          <tbody>
            {setup === null && <tr className="h-9"><td colSpan={9} className="px-2 text-muted">Loading…</td></tr>}
            {setup && shown.length === 0 && !stream && <tr className="h-9"><td colSpan={9} className="px-2 text-muted">No cameras · Scan or Add stream</td></tr>}
            {shown.map(row)}
            {stream && (
              <tr className="h-10 border-b border-line" data-testid="add-stream">
                <td />
                <td className="px-2"><input autoFocus className="field h-7 w-full" placeholder="name" aria-label="Stream camera name" value={stream.id} onChange={(e) => setStream({ ...stream, id: e.target.value })} /></td>
                <td colSpan={3} className="px-2"><input className="field h-7 w-full font-mono text-xs" placeholder="rtsp://…" aria-label="Stream address" value={stream.url}
                  onChange={(e) => setStream({ ...stream, url: e.target.value })} onKeyDown={(e) => e.key === "Enter" && void addStream()} /></td>
                <td colSpan={3} className="truncate px-2 text-xs text-danger" title={streamProblem ?? ""}>{(stream.id || stream.url) && streamProblem}</td>
                <td className="px-2 text-right"><Button small variant="primary" className="w-20" disabled={!!streamProblem} onClick={() => void addStream()}>Add</Button></td>
              </tr>
            )}
            {videos.length > 0 && (
              <tr className="h-8 border-b border-line">
                <td colSpan={9} className="px-2">
                  <button type="button" className="flex items-center gap-1 text-xs text-muted hover:text-fg" aria-expanded={showVideos} onClick={() => setShowVideos(!showVideos)}
                    title="Library videos can stand in for a camera">
                    {showVideos ? "▾" : "▸"} Library videos ({videos.length})
                  </button>
                </td>
              </tr>
            )}
            {showVideos && videos.map(row)}
          </tbody>
        </table>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}

export function StationsPage() {
  const { setup, status, run } = useSetup();
  const [creating, setCreating] = useState<string | null>(null);
  const [armed, confirm] = useConfirm();
  const problem = creating === null || creating === "" ? null : !NAME_RE.test(creating) ? "Letters, digits, - and _"
    : setup?.stations.some((s) => s.id.toLowerCase() === creating.toLowerCase()) ? `${creating} exists` : null;
  const create = async () => {
    if (!creating || problem) return;
    if (await run("Add station", () => api.putStation({ id: creating, name: "" }), `Added ${creating}`)) setCreating(null);
  };
  const assign = (c: SetupCamera, station: string | null) =>
    void run(`Move ${c.id}`, () => api.putCamera({ ...c, station }), station ? `${c.id} → ${station}` : `${c.id}: no station`);
  const rows = useMemo(() => (setup ? deviceRows(setup) : []), [setup]);
  const stateOf = (id: string) => rows.find((r) => r.camera?.id === id);
  // Found USB cameras not set up yet can go straight into a station under a suggested name.
  const fresh = rows.filter((r) => !r.camera && r.kind === "usb");
  const addFresh = (r: DeviceRow, station: string) => {
    const id = suggestId(r, setup?.cameras.map((c) => c.id) ?? []);
    void run(`Add ${id}`, () => api.putCamera({ id, name: "", source: r.source, max_side: 960, station }), `Added ${id} → ${station}`);
  };

  return (
    <>
      <PageBar>
        <Button className="w-28" onClick={() => setCreating(creating === null ? "" : null)} title="Add a station">+ Station</Button>
        {creating !== null && (
          <>
            <input autoFocus className="field h-7 w-48" placeholder="name" aria-label="New station name" value={creating} title="Letters, digits, - and _; Enter to add"
              onChange={(e) => setCreating(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter") void create(); if (e.key === "Escape") setCreating(null); }} />
            <span className="truncate text-xs text-danger">{problem}</span>
          </>
        )}
      </PageBar>
      <div className="min-h-0 flex-1 overflow-y-auto p-3" data-testid="stations">
        {setup?.stations.length === 0 && <Empty>No stations</Empty>}
        <div className="grid grid-cols-[repeat(auto-fill,minmax(320px,1fr))] gap-3">
          {setup?.stations.map((s) => {
            const mine = setup.cameras.filter((c) => c.station === s.id);
            const others = setup.cameras.filter((c) => c.station !== s.id);
            return (
              <section key={s.id} className="flex flex-col rounded-lg border border-line bg-panel" data-testid={`station-${s.id}`}>
                <header className="flex h-10 items-center gap-2 border-b border-line px-3">
                  <span className="truncate font-medium" title={s.id}>{s.id}</span>
                  <div className="min-w-0 flex-1"><NameInput value={s.name} label={`${s.id} name`} onCommit={(name) => void run(`Rename ${s.id}`, () => api.putStation({ ...s, name }))} /></div>
                  <Button small variant="danger" className="w-16" title="Delete this station; its cameras stay set up"
                    onClick={() => confirm(`del-${s.id}`, () => void run(`Delete ${s.id}`, () => api.deleteStation(s.id), `Deleted ${s.id}`))}>
                    {armed === `del-${s.id}` ? "Confirm" : "Delete"}
                  </Button>
                </header>
                <ul className="flex-1 py-1">
                  {mine.length === 0 && <li className="px-3 leading-8 text-muted">No cameras</li>}
                  {mine.map((c) => {
                    const r = stateOf(c.id);
                    return (
                      <li key={c.id} className="flex h-8 items-center gap-2 px-3" data-testid={`station-camera-${c.id}`}>
                        <span className="w-28 truncate font-medium" title={c.name || c.id}>{c.id}</span>
                        <span className="min-w-0 flex-1 truncate font-mono text-xs text-muted" title={c.source}>{c.source}</span>
                        {r && <span className="w-16 text-xs"><StateCell row={r} /></span>}
                        <button type="button" className="h-6 w-6 rounded-full text-muted hover:bg-raised hover:text-fg" title={`Take ${c.id} out of ${s.id}`} aria-label={`Take ${c.id} out`}
                          onClick={() => assign(c, null)}>✕</button>
                      </li>
                    );
                  })}
                </ul>
                <footer className="border-t border-line p-2">
                  <select className="field h-7 w-full" value="" aria-label={`Add a camera to ${s.id}`} disabled={others.length + fresh.length === 0}
                    title={others.length + fresh.length ? "A camera is in one station; picking one from another station moves it" : "No cameras found: Scan on Devices"}
                    onChange={(e) => {
                      const [kind, key] = [e.target.value.slice(0, 4), e.target.value.slice(4)];
                      const c = kind === "cam:" ? others.find((o) => o.id === key) : undefined;
                      const r = kind === "new:" ? fresh.find((f) => f.source === key) : undefined;
                      if (c) assign(c, s.id);
                      else if (r) addFresh(r, s.id);
                    }}>
                    <option value="">{others.length + fresh.length ? "Add camera…" : "No other cameras"}</option>
                    {others.map((c) => <option key={c.id} value={`cam:${c.id}`}>{c.id}{c.station ? ` (in ${c.station})` : ""}</option>)}
                    {fresh.map((r) => <option key={r.source} value={`new:${r.source}`}>{r.label} (new{r.state === "busy" ? ", busy" : ""})</option>)}
                  </select>
                </footer>
              </section>
            );
          })}
        </div>
      </div>
      <StatusLine text={status.text} tone={status.tone} />
    </>
  );
}
