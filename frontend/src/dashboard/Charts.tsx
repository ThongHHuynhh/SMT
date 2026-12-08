// Dashboard charts: each draws one widget's data inside its box (fills the box, never spills).
import { useEffect, useRef, useState, type ReactNode } from "react";
import { api } from "../api";
import { formatValue, niceTicks, shortLabel } from "../lib/metricsChart";
import { WINDOW_PERIOD, type Bucket, type GroupValue, type NodeRow, type TreeCamera, type TreeNode, type Widget, type WidgetData } from "../lib/dashboard";

const SERIES = ["var(--accent)", "#0d9488", "#d97706", "#9333ea", "#db2777", "#65a30d", "#0891b2", "#78716c"];
const RESULT_COLOR: Record<string, string> = { verified: "var(--ok)", deviation: "var(--danger)", unknown: "var(--muted)", missed: "var(--warn)" };
const RESULT_LABEL: Record<string, string> = { verified: "Passed", deviation: "Failed", unknown: "Unknown", missed: "Missed" };

function useSize<T extends HTMLElement>(): [React.RefObject<T | null>, { w: number; h: number }] {
  const ref = useRef<T>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize({ w: el.clientWidth, h: el.clientHeight }));
    ro.observe(el);
    setSize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);
  return [ref, size];
}

const groupName = (g: GroupValue) => (g.kind === "value" ? g.name : g.kind === "none" ? "(none)" : "(other)");

function Message({ children }: { children: ReactNode }) {
  return <div className="flex h-full items-center justify-center px-2 text-center text-xs text-muted">{children}</div>;
}

export function Tile({ data }: { data: WidgetData }) {
  return (
    <div className="flex h-full flex-col justify-center px-3" data-testid="chart-tile">
      <div className="truncate text-3xl font-semibold tabular-nums" title={String(data.total ?? "")}>{formatValue(data.total ?? null, data.unit ?? "")}</div>
    </div>
  );
}

/** Lines (chart "line") or stacked columns ("bar") per period; one series per split value. */
export function Series({ widget, data, bars }: { widget: Widget; data: WidgetData; bars: boolean }) {
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const buckets: Bucket[] = data.buckets ?? [];
  const names = [...new Set(buckets.flatMap((b) => b.groups.map(groupName)))].slice(0, SERIES.length);
  const split = names.length > 0;
  const valueOf = (b: Bucket, name?: string) => (name === undefined ? b.value : b.groups.find((g) => groupName(g) === name)?.value ?? null);
  const stackTop = (b: Bucket) => (split && bars ? names.reduce((s, n) => s + (valueOf(b, n) ?? 0), 0) : valueOf(b) ?? 0);
  const max = Math.max(0, ...buckets.map((b) => (split && !bars ? Math.max(0, ...names.map((n) => valueOf(b, n) ?? 0)) : stackTop(b))));
  const ticks = niceTicks(max, 3);
  const top = ticks[ticks.length - 1] || 1;
  const axis = 40, legend = split ? 16 : 0, bottom = 16;
  const plotH = Math.max(10, h - bottom - legend - 6);
  const slot = buckets.length ? (w - axis) / buckets.length : 0;
  const y = (v: number) => 4 + plotH - (v / top) * plotH;
  const period = WINDOW_PERIOD[widget.window];
  const every = Math.max(1, Math.ceil(44 / Math.max(slot, 1)));
  if (!buckets.length) return <Message>No data</Message>;
  return (
    <div ref={ref} className="h-full w-full" data-testid={`chart-${bars ? "bar" : "line"}`}>
      {w > 0 && (
        <svg width={w} height={h} role="img" aria-label={widget.title}>
          {ticks.map((t) => (
            <g key={t}>
              <line x1={axis} x2={w} y1={y(t)} y2={y(t)} stroke="var(--line)" />
              <text x={axis - 4} y={y(t) + 3} textAnchor="end" fontSize={10} fill="var(--muted)">{formatValue(t, data.unit ?? "")}</text>
            </g>
          ))}
          {bars
            ? buckets.map((b, i) => {
              let base = 0;
              const bw = Math.max(2, Math.min(28, slot * 0.7));
              const x = axis + i * slot + (slot - bw) / 2;
              const parts = split ? names.map((n, k) => ({ v: valueOf(b, n) ?? 0, c: SERIES[k]! })) : [{ v: valueOf(b) ?? 0, c: SERIES[0]! }];
              return (
                <g key={b.start}>
                  <title>{`${b.label}: ${formatValue(stackTop(b), data.unit ?? "")}`}</title>
                  {parts.map((p, k) => {
                    const r = <rect key={k} x={x} y={y(base + p.v)} width={bw} height={Math.max(0, y(base) - y(base + p.v))} fill={p.c} rx={2} />;
                    base += p.v;
                    return r;
                  })}
                </g>
              );
            })
            : (split ? names : [undefined]).map((n, k) => {
              const pts = buckets.map((b, i) => [axis + i * slot + slot / 2, valueOf(b, n)] as const).filter((p): p is readonly [number, number] => p[1] !== null);
              return <polyline key={n ?? "all"} fill="none" stroke={SERIES[k]} strokeWidth={2} points={pts.map(([px, v]) => `${px},${y(v)}`).join(" ")} />;
            })}
          {buckets.map((b, i) => (i % every === 0 ? (
            <text key={b.start} x={axis + i * slot + slot / 2} y={4 + plotH + 13} textAnchor="middle" fontSize={10} fill="var(--muted)">{shortLabel(b.label, period)}</text>
          ) : null))}
          {split && names.map((n, k) => (
            <g key={n} transform={`translate(${axis + k * Math.max(60, (w - axis) / names.length)}, ${h - 4})`}>
              <rect y={-8} width={8} height={8} rx={2} fill={SERIES[k]} />
              <text x={11} fontSize={10} fill="var(--muted)">{n.length > 12 ? `${n.slice(0, 11)}…` : n}</text>
            </g>
          ))}
        </svg>
      )}
    </div>
  );
}

export function Donut({ data, results }: { data: WidgetData; results?: boolean }) {
  const [ref, { w, h }] = useSize<HTMLDivElement>();
  const groups = (data.group_totals ?? []).filter((g) => (g.value ?? 0) > 0);
  const total = groups.reduce((s, g) => s + (g.value ?? 0), 0);
  const r = Math.max(10, Math.min(w * 0.45, h) / 2 - 4);
  const color = (g: GroupValue, k: number) => (results ? RESULT_COLOR[g.name] ?? "var(--muted)" : SERIES[k % SERIES.length]!);
  const label = (g: GroupValue) => (results ? RESULT_LABEL[g.name] ?? groupName(g) : groupName(g));
  if (!total) return <Message>No data</Message>;
  let angle = -Math.PI / 2;
  return (
    <div ref={ref} className="flex h-full w-full items-center gap-3 px-2" data-testid={results ? "chart-passfail" : "chart-donut"}>
      <svg width={2 * r + 8} height={2 * r + 8} className="shrink-0" role="img">
        {groups.map((g, k) => {
          const share = (g.value ?? 0) / total;
          const a0 = angle;
          angle += share * 2 * Math.PI;
          const large = share > 0.5 ? 1 : 0;
          const c = r + 4, p = (a: number) => `${c + r * Math.cos(a)} ${c + r * Math.sin(a)}`;
          const d = share >= 0.9999 ? `M${c} ${c - r} A${r} ${r} 0 1 1 ${c - 0.01} ${c - r}` : `M${p(a0)} A${r} ${r} 0 ${large} 1 ${p(angle)}`;
          return <path key={groupName(g)} d={d} fill="none" stroke={color(g, k)} strokeWidth={Math.max(6, r * 0.35)}><title>{`${label(g)}: ${g.value}`}</title></path>;
        })}
      </svg>
      <ul className="min-w-0 flex-1 text-xs">
        {groups.map((g, k) => (
          <li key={groupName(g)} className="flex items-center gap-1 leading-5">
            <span className="h-2 w-2 shrink-0 rounded-sm" style={{ background: color(g, k) }} />
            <span className="min-w-0 flex-1 truncate">{label(g)}</span>
            <span className="tabular-nums text-muted">{Math.round(((g.value ?? 0) / total) * 100)}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ResultsTable({ data }: { data: WidgetData }) {
  const rows = data.rows ?? [];
  if (!rows.length) return <Message>No results</Message>;
  const text = (v: unknown) => (v === null || v === undefined || v === "" ? "–" : String(v));
  return (
    <div className="h-full overflow-y-auto" data-testid="chart-table">
      <table className="w-full table-fixed text-xs">
        <thead className="sticky top-0 bg-panel text-left text-muted">
          <tr className="h-6"><th className="w-20 px-2">Time</th><th className="w-40 px-2">What</th><th className="px-2">Action · subject</th><th className="w-20 px-2">Camera</th><th className="w-28 px-2">Node</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={text(r.event_id)} className="h-6 border-t border-line">
              <td className="px-2 tabular-nums text-muted">{new Date(text(r.recorded_at)).toLocaleTimeString()}</td>
              <td className="truncate px-2" title={text(r.category)}>{text(r.category).replaceAll("_", " ")}</td>
              <td className="truncate px-2">{[r.observed_action, r.subject].filter(Boolean).map(String).join(" · ") || "–"}</td>
              <td className="truncate px-2">{text(r.camera_id)}</td>
              <td className="truncate px-2">{text(r.node_id)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function NodesTable({ data, nodes, onNode }: { data: WidgetData; nodes: TreeNode[]; onNode?: (id: string) => void }) {
  const rows: NodeRow[] = data.nodes ?? [];
  const title = new Map(nodes.map((n) => [n.id, n.title]));
  if (!rows.length) return <Message>No node runs in this window</Message>;
  return (
    <div className="h-full overflow-y-auto" data-testid="chart-nodes">
      <table className="w-full table-fixed text-xs">
        <thead className="sticky top-0 bg-panel text-left text-muted">
          <tr className="h-6">
            <th className="w-40 px-2">Node</th><th className="w-16 px-2 text-right">Runs</th><th className="w-16 px-2 text-right">Failed</th>
            <th className="w-20 px-2 text-right" title="Upper bound across minutes">p95 ms</th><th className="w-16 px-2 text-right">Events</th><th className="px-2">Last error</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.node_id} className={`h-6 border-t border-line ${onNode ? "cursor-pointer hover:bg-raised" : ""}`} onClick={() => onNode?.(r.node_id)}
              title={onNode ? "Open this node" : undefined} data-testid={`node-row-${r.node_id}`}>
              <td className="truncate px-2 font-medium">{r.node_id}<span className="ml-1 font-normal text-muted">{title.get(r.node_id) ?? ""}</span></td>
              <td className="px-2 text-right tabular-nums">{r.runs}</td>
              <td className={`px-2 text-right tabular-nums ${r.failed ? "text-danger" : ""}`}>{r.failed}</td>
              <td className="px-2 text-right tabular-nums">{r.p95_ms.toFixed(1)}</td>
              <td className="px-2 text-right tabular-nums">{r.events}</td>
              <td className="truncate px-2 text-danger" title={r.last_error ?? ""}>{r.last_error ?? ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The camera's picture: live while Live uses it (every second), else its last picture. */
export function CameraPicture({ camera }: { camera: TreeCamera | undefined }) {
  const [url, setUrl] = useState<string | null>(null);
  const [missing, setMissing] = useState("");
  const source = camera?.source;
  useEffect(() => {
    if (!source) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const ctl = new AbortController();
    const load = async () => {
      try {
        const p = await api.cameraPicture(source, ctl.signal);
        setUrl(URL.createObjectURL(p.blob));
        setMissing("");
        timer = setTimeout(() => void load(), p.kind === "live" ? 1000 : 10_000);
      } catch (e) {
        if (ctl.signal.aborted) return;
        setUrl(null);
        setMissing(e instanceof Error ? e.message : "No picture");
        timer = setTimeout(() => void load(), 10_000);
      }
    };
    void load();
    return () => { ctl.abort(); clearTimeout(timer); };
  }, [source]);
  useEffect(() => () => { if (url) URL.revokeObjectURL(url); }, [url]);
  if (!camera) return <Message>No camera</Message>;
  return (
    <div className="flex h-full items-center justify-center bg-black/80" data-testid="chart-picture">
      {url ? <img src={url} alt={camera.name} className="h-full w-full object-contain" /> : <span className="text-xs text-muted">{missing || "—"}</span>}
    </div>
  );
}
