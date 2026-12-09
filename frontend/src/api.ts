// Typed client for docs/api-v1.md. Shapes mirror the contract; keep them in sync.
import type { Layout, Level, Scope, Tree, Widget, WidgetData } from "./lib/dashboard";

export type Issue = { severity: "error" | "warning"; message: string; node_id: string | null };

export type GraphNode = {
  id: string;
  type: string;
  params: Record<string, unknown>;
  position?: { x: number; y: number };
  ui?: Record<string, unknown>;
};
export type GraphEdge = { source: string; source_port: string; target: string; target_port: string };
export type Graph = {
  schema_version: 1;
  name: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  ui?: Record<string, unknown>;
};
export type GraphListItem = { name: string; title: string; updated_at: string };

export type JSONSchema = {
  type?: string | string[];
  title?: string;
  description?: string;
  default?: unknown;
  enum?: unknown[];
  const?: unknown;
  $ref?: string;
  anyOf?: JSONSchema[];
  oneOf?: JSONSchema[];
  allOf?: JSONSchema[];
  properties?: Record<string, JSONSchema>;
  required?: string[];
  $defs?: Record<string, JSONSchema>;
  definitions?: Record<string, JSONSchema>;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  multipleOf?: number;
  maxLength?: number;
  items?: JSONSchema;
  "x-widget"?: string; // a custom editor for this param, e.g. "zones"
  "x-option-labels"?: Record<string, string>; // display names for enum values (model choices)
};

export type Stage = "input" | "preprocess" | "inference" | "logic" | "result";
export type Port = { name: string; type: string; required: boolean; description: string };
export type NodeType = {
  type: string;
  stage: Stage;
  title: string;
  description: string;
  inputs: Port[];
  outputs: Port[];
  params_schema: JSONSchema;
  side_effect: "none" | "external";
  stateful: boolean;
  deprecated: boolean;
  hidden?: boolean; // left out of the palette (a newer node does the job); runs as usual
};
export type Catalog = { stages: string[]; port_types: Record<string, string>; nodes: NodeType[] };

export type ValidateResult = { valid: boolean; issues: Issue[]; hash: string | null };

export type DeploymentSummary = {
  schema_version?: 1;
  revision: number;
  graph_hash?: string;
  deployed_at?: string;
  station_id?: string;
  note?: string;
  rollback_of?: number | null;
  graph_name?: string; // the graph's title
  workflow?: string | null; // the saved workflow it came from (newer revisions)
  error?: string; // unreadable revision file
};
export type Deployment = DeploymentSummary & { graph: Graph };
export type DeploymentHistory = { active_revision: number | null; revisions: DeploymentSummary[] };

export type EventRow = {
  event_id: string;
  category: string;
  ts: number;
  recorded_at: string;
  station_id: string;
  camera_id: string;
  deployment_revision: number | null;
  verification: string;
  review_status: string;
  score: number | null;
  recipe_id: string | null;
  recipe_version: number | null;
  cycle_id: string | null;
  product_id: string | null;
  observed_action: string | null;
  expected_action: string | null;
  model_version: string | null;
  clip_path: string | null;
  evidence: Record<string, unknown>;
  subject: string | null; // what: "person", "hand:right", "object:cart"
  track_id: string | null; // which one, stable while tracked
  zone_id: string | null; // where
};

/** A ready group of nodes and alert rules (configs/packs). */
export type MonitorPack = { id: string; title: string; description: string; details: string; monitor: "safety" | "action" | "procedure"; default_name: string };
export type PackAdded = { graph: Graph; added: string[]; reused: string[]; changed: string[] };

export type AlertLevel = "warn" | "alert";
export type AlertStatus = "open" | "acknowledged" | "closed";
/** Raised by the Event manager; repeats within the rule's cooldown add to `count`. */
export type Alert = {
  alert_id: string;
  station_id: string;
  camera_id: string;
  deployment_revision: number | null;
  rule: string;
  level: AlertLevel;
  message: string;
  status: AlertStatus;
  category: string;
  subject: string | null;
  track_id: string | null;
  zone_id: string | null;
  observed_action: string | null;
  first_ts: number;
  last_ts: number;
  count: number;
  first_event_id: string;
  last_event_id: string;
  created_at: string;
  updated_at: string;
  acknowledged_at: string | null;
  closed_at: string | null;
  clip: boolean; // an evidence clip is stored on this server
};
export type AlertQuery = { status?: AlertStatus[]; level?: AlertLevel[]; station_id?: string; limit?: number };

/** Text fields take * (any run) and ? (one character); case-sensitive. */
export type EventQuery = {
  limit?: number; categories?: string[]; subject?: string; track_id?: string; zone_id?: string;
  action?: string; camera_id?: string; station_id?: string;
};

export type Video = {
  id: string;
  name: string;
  size_bytes: number;
  duration_s: number;
  fps: number;
  width: number;
  height: number;
  frames: number;
  added_at: string;
};

export type ProcedureStep = { id: string; name: string; description: string };
export type Procedure = { id: string; name: string; description: string; steps: ProcedureStep[] };

export type Segment = { step_id: string; start_s: number; end_s: number };
export type Labels = {
  video_id: string;
  procedure_id: string;
  role: "demo" | "test";
  segments: Segment[];
  updated_at: string;
};

export type LabelSummary = { video_id: string; procedure_id: string; role: "demo" | "test"; segments: number; updated_at: string };

/** A taught set; `error` instead of the fields when its files are unreadable. */
export type PrototypeSet = {
  name: string; procedure_id?: string; encoder_id?: string; created_at?: string;
  references?: Record<string, number>; sources?: { video_id: string; windows: number }[]; error?: string;
};
export type JobStatus = "queued" | "running" | "done" | "failed" | "cancelled";
export type LearningRequest = { graph_name: string; procedure_id: string; video_ids?: string[] | null; stride_s?: number; max_side?: number | null };
export type TeachRequest = LearningRequest & { name: string };
export type BenchmarkOverall = {
  videos: number; cells: number; accuracy: number; macro_f1: number; per_class_f1: Record<string, number>; edit: number;
  "f1@10": number; "f1@25": number; "f1@50": number; unknown_rate: number; missing_rate: number; live_macro_f1: number;
};
export type DraftRequest = { video_id: string; procedure_id: string; model?: "qwen3-vl-2b" | "qwen3-vl-2b-ollama"; every_s?: number; smooth?: number; min_s?: number };
export type LearningJob = {
  id: string; kind: "teach" | "benchmark" | "draft"; status: JobStatus; progress: number;
  request: TeachRequest | LearningRequest | DraftRequest; created_at: string; started_at: string | null; finished_at: string | null;
  error: string | null;
  result: (Record<string, unknown> & { overall?: BenchmarkOverall; references?: Record<string, number>; name?: string; segments?: Segment[]; samples?: number; unreadable?: number }) | null;
};

export type RunStatus = "queued" | "running" | "done" | "failed";
export type NodeTickStatus = { status: "ok" | "skipped" | "failed" | "preview_blocked"; ms: number; message: string };
export type Tick = {
  ts: number;
  nodes: Record<string, NodeTickStatus>;
  outputs: Record<string, Record<string, unknown>>;
};
export type Run = {
  id: string;
  status: RunStatus;
  progress: number;
  video_id: string;
  graph: Graph;
  stride_s: number;
  max_side: number | null;
  store_events: boolean;
  created_at: string;
  error: string | null;
  summary: Record<string, unknown> | null;
  ticks?: Tick[];
};
export type RunRequest = {
  video_id: string;
  graph?: Graph;
  graph_name?: string;
  stride_s?: number;
  max_side?: number | null;
  store_events?: boolean;
};

/** A non-2xx response. `issues` is set when the body was `{detail: {issues}}`. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly issues: Issue[] = [],
  ) {
    super(message);
  }
}

const BASE = "/v1";

function detailMessage(detail: unknown): { message: string; issues: Issue[] } {
  if (typeof detail === "string") return { message: detail, issues: [] };
  if (detail && typeof detail === "object" && "issues" in detail && Array.isArray(detail.issues)) {
    const issues = detail.issues as Issue[];
    return { message: issues.map((i) => i.message).join("; "), issues };
  }
  if (Array.isArray(detail)) {
    // FastAPI request validation: [{loc, msg}]
    const parts = detail.map((d: { loc?: unknown[]; msg?: string }) =>
      [Array.isArray(d.loc) ? d.loc.slice(1).join(".") : "", d.msg ?? ""].filter(Boolean).join(": "),
    );
    return { message: parts.join("; "), issues: [] };
  }
  return { message: JSON.stringify(detail), issues: [] };
}

async function request<T>(method: string, path: string, body?: unknown, init?: RequestInit): Promise<{ status: number; data: T }> {
  const headers: Record<string, string> = {};
  let payload: BodyInit | undefined;
  if (body instanceof FormData) payload = body;
  else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  let res: Response;
  try {
    res = await fetch(BASE + path, { method, headers, body: payload, ...init });
  } catch (e) {
    if (init?.signal?.aborted) throw e; // caller cancelled; not a backend problem
    throw new ApiError(0, "Backend unreachable");
  }
  if (res.status === 204) return { status: 204, data: undefined as T };
  const text = await res.text();
  let data: unknown = undefined;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!res.ok) {
    const detail = data && typeof data === "object" && "detail" in data ? (data as { detail: unknown }).detail : data;
    const { message, issues } = detailMessage(detail ?? res.statusText);
    throw new ApiError(res.status, message || `HTTP ${res.status}`, issues);
  }
  return { status: res.status, data: data as T };
}

/** Cameras and stations of this edge PC (Cameras page). A camera is in at most one station. */
export type SetupCamera = { id: string; name: string; source: string; max_side: number | null; station: string | null };
export type SetupStation = { id: string; name: string };
export type FoundCamera = {
  source: string; kind: "usb" | "video"; label: string; state: "free" | "in_use" | "busy";
  width: number | null; height: number | null; camera: string | null;
};
export type ProviderReport = { name: string; status: "ok" | "error"; count: number; duration_ms: number; message: string };
export type CameraSetup = {
  cameras: SetupCamera[]; stations: SetupStation[];
  scan: { scanned_at: string; found: FoundCamera[]; providers: ProviderReport[] } | null;
};
/** A camera open now (camera hub): Live and the editor's run read it, only Cameras closes it. */
export type OpenCamera = {
  source: string; connected: boolean; closing: boolean; users: string[]; frames: number; reconnects: number;
  error: string | null; fps: number; size: [number, number] | null; last_frame_age_s: number | null;
  opened_at: number; seconds: number; max_side: number | null;
};

export type EditorNode = { status: string; ms: number; message: string; summary: Record<string, unknown>; picture: boolean };
export type EditorRun = {
  running: boolean; run_id: string | null; mode: "once" | "continuous" | null; seq: number; tick_ts?: number | null;
  started_at?: number; error: string | null; sources: Record<string, string>; nodes: Record<string, EditorNode>;
};

export type LiveCamera = { id: string; source: string; max_side: number | null };
export type LiveConfig = {
  source: string; max_side: number | null; stride_s: number; autostart: boolean;
  cameras?: LiveCamera[]; // several cameras of one station; empty: the single source above
  warmup?: boolean; // load the graph's models at start
};
export type LiveCameraStatus = { id: string; connected: boolean; frames: number; reconnects: number; error: string | null; fps: number; last_frame_age_s?: number | null; session?: string | null };
export type AsyncNodeStats = { pending: number; oldest_age_s: number | null; submitted: number; completed: number; rejected: number; timeouts: number; failed: number; run_s_p50: number | null; run_s_p95: number | null; wait_s_p50: number | null; wait_s_p95: number | null };
export type LiveStatus = {
  running: boolean;
  want_running: boolean; // Start pressed (or autostart) and not stopped: retried when down
  run_id: string; // changes on every (re)start, also across server restarts
  failing_nodes: Record<string, string>; // node id -> message, on the latest tick
  revision: number | null;
  started_at: number | null;
  error: string | null;
  camera: LiveCameraStatus | null; // the first camera
  cameras?: LiveCameraStatus[];
  async?: Record<string, AsyncNodeStats>; // per async node (vision models)
  models?: Record<string, string>; // warm-up: node id -> loading / ready / error
  stats: { frames: number; ticks: number; ticks_with_failures: number; ticks_dropped: number; tick_ms_p50: number | null; tick_ms_max: number | null; error: string | null } | null;
  last_seq: number;
  config: LiveConfig;
};
export type LiveTick = Tick & { seq: number };
export type LiveStay = { node: string; zone_id: string; subject: string | null; track_id: string | null; since: number };
/** Where a Process recipe stands (backend CycleManager.snapshot). */
export type ProcedureView = {
  recipe: string;
  steps: { id: string; optional: boolean }[];
  cycles: { camera_id: string; cycle_id: string; started_ts: number; last_ts: number; current: string | null; done: string[]; missing: string[]; next: string | null }[];
  next: string | null; // first step when no cycle is open
  last_deviation: { category: string; ts: number; camera_id: string; expected: string | null; observed: string | null } | null;
  completed: number;
  verified: number;
};
export type LiveTicks = {
  run_id: string; ticks: LiveTick[]; more: boolean; open_stays: LiveStay[]; last_seq: number;
  views?: Record<string, unknown>; // node id -> what it shows now (Process recipe: ProcedureView)
};

export type MetricMeasure = "count" | "distinct_tracks" | "sum" | "mean" | "p50" | "p95" | "max" | "share_of_time" | "rate" | "state_time";
export type MetricPeriod = "hour" | "shift" | "day";
export type MetricGroup = "none" | "zone" | "subject" | "track" | "action" | "camera" | "station";
export type MetricSpec = {
  name: string; title: string; where: Record<string, unknown>; measure: MetricMeasure;
  field_name: string; period: MetricPeriod; group_by: MetricGroup;
  rate_of?: Record<string, unknown> | null; // rate: share of the events that also match this
  source?: "events" | "inspections" | "occurrences"; // current (corrected) results
};
export type InspectionStatus = "open" | "passed" | "failed" | "unknown" | "missed";
export type Inspection = {
  inspection_id: string; station_id: string; monitor_id: string; entity_id: string; predicate: string;
  action: string | null; camera_id: string; trigger_event_id: string; cycle_id: string | null;
  trigger_ts: number; deadline_ts: number | null; status: InspectionStatus; machine_status: InspectionStatus;
  expected: unknown; observed: unknown; reason: string; evidence: Record<string, unknown>;
  revision: number; synthetic: boolean; opened_at: string; resolved_at: string | null;
};
export type InspectionRevision = { inspection_id: string; revision: number; status: InspectionStatus; previous_status: InspectionStatus; reason: string; reviewer: string; created_at: string };
export type ObservationRecord = {
  observation_id: string; camera_id: string; source_session: string; value: unknown; validity: "valid" | "invalid" | "unobservable" | "failed";
  reason: string; t_start: number; t_end: number; completed_ts: number; evidence_ids: string[];
  frames: { camera_id: string; ts: number; region: number[] }[]; provenance: { model_id?: string | null; prompt_version?: string | null };
  sources?: { camera_id: string; role: string; value: unknown }[]; outcome?: string | null; synthetic?: boolean;
};
export type InspectionDetail = Inspection & { revisions: InspectionRevision[]; observations: ObservationRecord[] };
export type OccurrenceStatus = "confirmed" | "uncertain" | "expired" | "interrupted" | "rejected";
export type Occurrence = {
  occurrence_id: string; station_id: string; monitor_id: string; entity_id: string; action: string; camera_id: string;
  status: OccurrenceStatus; machine_status: OccurrenceStatus; first_ts: number; last_ts: number; completed_ts: number | null;
  reason: string; revision: number; synthetic: boolean; recorded_at: string;
  record: { phases?: string[]; completed_windows?: number; cameras?: string[]; frame_ids?: string[]; ambiguous?: boolean; late?: number; provenance?: { model_id?: string | null; task_version?: string | null; graph_hash?: string | null; prompt_version?: string | null } };
};
export type OccurrenceRevision = { occurrence_id: string; revision: number; status: OccurrenceStatus; previous_status: OccurrenceStatus; reason: string; reviewer: string; created_at: string };
export type OccurrenceDetail = Occurrence & { revisions: OccurrenceRevision[]; observations: (ObservationRecord & { phase?: string | null; prompt?: string; raw?: string; window_id?: string | null })[] };
/** kind "none": events without the split value; "other": the folded tail. */
export type MetricGroupValue = { name: string; kind: "value" | "none" | "other"; value: number | null };
export type MetricBucket = { start: string; end: string; label: string; value: number | null; groups: MetricGroupValue[]; events: number };
export type MetricResult = {
  spec: MetricSpec; unit: string; buckets: MetricBucket[]; total: number | null; events_read: number;
  from: string; to: string; truncated: boolean; timezone: string;
};

export type AssistProviderName = "local" | "anthropic" | "openai" | "claude_cli" | "codex_cli";
export type AssistProvider = {
  title: string; model: string; timeout_s: number;
  base_url?: string; // API providers
  key?: "saved" | "env" | "none"; key_env?: string | null; // API providers
  login?: "own" | "existing"; // CLI providers
};
export type AssistConfig = { provider: AssistProviderName; providers: Record<AssistProviderName, AssistProvider> };
export type AssistProviderPatch = { model?: string; base_url?: string; login?: "own" | "existing"; timeout_s?: number; api_key?: string };
export type AssistTest = { ok: boolean; provider: AssistProviderName; model?: string; reply?: string; error?: string; elapsed_s: number };
export type AssistDraft = {
  id: string; ok: boolean; goal: string; provider: AssistProviderName; model: string; rounds: number; summary: string;
  graph: Graph | null; metrics: MetricSpec[]; todo: string[]; review: string[]; problems: string[]; warnings: string[];
  elapsed_s: number; created_at: string;
};

/** Results → Model calls: one vision-model call, kept in memory only (docs/api-v1.md). */
export type ModelCallVerdict = { node_id: string; verdict: string; value: unknown; reason: string };
export type ModelCall = {
  seq: number; call_id: string; at: number; source: "live" | "editor"; run_id: string; station_id: string;
  node_id: string; camera_id: string; frame_ts: number | null; model_id: string; prompt: string; answer: string;
  latency_s: number | null; error: string | null; truncated: boolean; sent: number; pictures: number;
  verdicts: ModelCallVerdict[];
};
export type ModelCallStats = { kept: number; bytes: number; last_seq: number; dropped: number; max_calls: number; max_bytes: number };
export type ModelCallQuery = { source?: "live" | "editor" | ""; node_id?: string; limit?: number };

/** Live → Workflow: what each node of the Live run got and gave (memory only, docs/api-v1.md). */
export type LiveNodes = { run_id: string | null; revision: number | null; running: boolean; seq: number; nodes: Record<string, EditorNode & { seq: number }> };
export type ResultRow = {
  kind: "event" | "observation" | "action" | "answer" | "count"; label: string; verdict: string; value: unknown; reason: string;
  ts: number | null; camera: string; who: string; call_ids: string[]; node_id: string; seq: number; at: number;
  event_id?: string; observation_id?: string; occurrence_id?: string;
};
export type NodeTick = {
  seq: number; ts: number; at: number; status: string; ms: number; message: string;
  inputs: Record<string, unknown>; outputs: Record<string, unknown>; rows: Omit<ResultRow, "node_id" | "seq" | "at">[];
};
export type NodeHistory = { run_id: string; revision: number | null; node_id: string; type: string; asynchronous: boolean; seq: number; ticks: NodeTick[] };

const get = async <T>(path: string, signal?: AbortSignal) => (await request<T>("GET", path, undefined, { signal })).data;
const enc = encodeURIComponent;

export const api = {
  nodes: () => get<Catalog>("/nodes"),
  validate: async (graph: Graph) => (await request<ValidateResult>("POST", "/graphs/validate", graph)).data,

  graphs: () => get<GraphListItem[]>("/graphs"),
  graph: (name: string) => get<Graph>(`/graphs/${enc(name)}`),
  saveGraph: async (name: string, graph: Graph) => (await request<Graph>("PUT", `/graphs/${enc(name)}`, graph)).data,
  deleteGraph: async (name: string) => void (await request("DELETE", `/graphs/${enc(name)}`)),

  cameraSetup: () => get<CameraSetup>("/camera-setup"),
  scanCameras: async () => (await request<CameraSetup>("POST", "/camera-setup/scan")).data,
  putCamera: async ({ id, ...body }: SetupCamera) => (await request<CameraSetup>("PUT", `/camera-setup/cameras/${enc(id)}`, body)).data,
  deleteCamera: async (id: string) => (await request<CameraSetup>("DELETE", `/camera-setup/cameras/${enc(id)}`)).data,
  putStation: async ({ id, ...body }: SetupStation) => (await request<CameraSetup>("PUT", `/camera-setup/stations/${enc(id)}`, body)).data,
  deleteStation: async (id: string) => (await request<CameraSetup>("DELETE", `/camera-setup/stations/${enc(id)}`)).data,
  openCameras: (signal?: AbortSignal) => get<OpenCamera[]>("/camera-setup/open", signal),
  openCamera: async (source: string, max_side: number | null) => (await request<OpenCamera[]>("POST", "/camera-setup/open", { source, max_side })).data,
  /** Refused (409) while Live or an editor run reads the camera. */
  closeCamera: async (source: string) => (await request<OpenCamera[]>("POST", "/camera-setup/close", { source })).data,

  /** A camera's small picture: live (the camera is open), scan (USB, at the last scan), video or stream. */
  cameraPicture: async (source: string, signal?: AbortSignal) => {
    const res = await fetch(`${BASE}/camera-setup/picture?source=${enc(source)}`, { signal, cache: "no-store" });
    if (!res.ok) throw new ApiError(res.status, res.status === 404 ? "No picture" : `HTTP ${res.status}`);
    return { blob: await res.blob(), kind: res.headers.get("X-Picture") ?? "", at: Number(res.headers.get("X-Picture-At") ?? 0) };
  },
  /** The editor's own run of the canvas (preview mode: nothing is stored). */
  editorRun: async (graph: Graph, mode: "once" | "continuous", stride_s = 0.5) =>
    (await request<EditorRun>("POST", "/editor/run", { graph, mode, stride_s })).data,
  editorStop: async () => (await request<EditorRun>("POST", "/editor/stop")).data,
  editorStatus: (signal?: AbortSignal) => get<EditorRun>("/editor/run", signal),
  editorPictureUrl: (node: string, side: number, seq: number) => `${BASE}/editor/picture/${enc(node)}?side=${side}&seq=${seq}`,
  dashboardTree: () => get<Tree>("/dashboard/tree"),
  dashboardLayout: (level: Level, key: string) => get<{ layout: Layout; saved: boolean }>(`/dashboard/layout?level=${level}&key=${enc(key)}`),
  saveDashboardLayout: async (level: Level, key: string, layout: Layout) =>
    (await request<{ layout: Layout; saved: boolean }>("PUT", `/dashboard/layout?level=${level}&key=${enc(key)}`, layout)).data,
  resetDashboardLayout: async (level: Level, key: string) =>
    (await request<{ layout: Layout; saved: boolean }>("DELETE", `/dashboard/layout?level=${level}&key=${enc(key)}`)).data,
  dashboardData: async (scope: Scope, widgets: Widget[], signal?: AbortSignal) =>
    (await request<{ at: string; widgets: Record<string, WidgetData> }>("POST", "/dashboard/data", { scope, widgets }, { signal })).data,
  live: (signal?: AbortSignal) => get<LiveStatus>("/live", signal),
  setLiveConfig: async (config: LiveConfig) => (await request<LiveStatus>("PUT", "/live/config", config)).data,
  liveStart: async () => (await request<LiveStatus>("POST", "/live/start")).data,
  liveStop: async () => (await request<LiveStatus>("POST", "/live/stop")).data,
  /** Ticks after `after`, oldest first; `more` means ask again. `open_stays`: who is in which zone now. */
  liveTicks: (after: number, signal?: AbortSignal) => get<LiveTicks>(`/live/ticks?after=${after}`, signal),
  /** The newest camera frame as a JPEG blob (404 until the first frame). */
  liveFrame: async (signal?: AbortSignal, camera?: string) => {
    const res = await fetch(`${BASE}/live/frame.jpg${camera ? `?camera=${enc(camera)}` : ""}`, { signal, cache: "no-store" });
    if (!res.ok) throw new ApiError(res.status, res.status === 404 ? "No frame yet" : `HTTP ${res.status}`);
    return res.blob();
  },
  activeDeployment: () => get<Deployment>("/deployments/active"),
  metrics: () => get<MetricSpec[]>("/metrics"),
  saveMetric: async (spec: MetricSpec) => (await request<MetricSpec>("PUT", `/metrics/${enc(spec.name)}`, spec)).data,
  deleteMetric: async (name: string) => void (await request("DELETE", `/metrics/${enc(name)}`)),
  /** Values of a (possibly unsaved) definition over [from, to). */
  queryMetric: async (spec: MetricSpec, from: string, to: string, signal?: AbortSignal) =>
    (await request<MetricResult>("POST", "/metrics/query", { spec, from, to }, { signal })).data,
  deployments: () => get<DeploymentHistory>("/deployments"),
  deployment: (revision: number) => get<Deployment>(`/deployments/${revision}`),
  /** status 201 = new revision, 200 = unchanged. 422 throws ApiError with issues. */
  /** `workflow`: the saved graph it comes from, so results group by workflow across revisions. */
  deploy: (graph: Graph, note: string, workflow?: string) => request<Deployment>("POST", "/deployments", { graph, note, workflow }),
  rollback: async (revision?: number) => (await request<Deployment>("POST", "/deployments/rollback", revision === undefined ? {} : { revision })).data,

  events: (q: EventQuery) => {
    const params = new URLSearchParams();
    if (q.limit) params.set("limit", String(q.limit));
    for (const c of q.categories ?? []) params.append("category", c);
    for (const key of ["subject", "track_id", "zone_id", "action", "camera_id", "station_id"] as const) {
      const v = q[key];
      if (v) params.set(key, v); // sent as typed; "" means no filter
    }
    const qs = params.toString();
    return get<EventRow[]>(`/events${qs ? `?${qs}` : ""}`);
  },

  packs: () => get<MonitorPack[]>("/packs"),
  /** The graph with the pack added; nothing is saved. */
  addPack: async (id: string, graph: Graph, name: string) => (await request<PackAdded>("POST", `/packs/${enc(id)}/add`, { graph, name })).data,
  /** Newest first; in memory on the server only, never cached. */
  modelCalls: async (q: ModelCallQuery, signal?: AbortSignal) => {
    const params = new URLSearchParams();
    if (q.source) params.set("source", q.source);
    if (q.node_id) params.set("node_id", q.node_id);
    params.set("limit", String(q.limit ?? 100));
    return get<{ calls: ModelCall[]; stats: ModelCallStats }>(`/model-calls?${params.toString()}`, signal);
  },
  modelCall: (id: string, signal?: AbortSignal) => get<ModelCall>(`/model-calls/${enc(id)}`, signal),
  liveNodes: (signal?: AbortSignal) => get<LiveNodes>("/live/nodes", signal),
  /** Newest first; only ticks after `after` (a seq) when given. */
  liveNodeHistory: (id: string, after = 0, limit = 600, signal?: AbortSignal) =>
    get<NodeHistory>(`/live/nodes/${enc(id)}/history?after=${after}&limit=${limit}`, signal),
  liveNodePictureUrl: (id: string, side: number, seq: number) => `${BASE}/live/nodes/${enc(id)}/picture?side=${side}&seq=${seq}`,
  liveResults: async (nodes: string[], limit = 200, signal?: AbortSignal) =>
    (await get<{ rows: ResultRow[] }>(`/live/results?${nodes.map((n) => `node=${enc(n)}`).join("&")}&limit=${limit}`, signal)).rows,
  modelCallPictureUrl: (id: string, n: number) => `${BASE}/model-calls/${enc(id)}/pictures/${n}`,
  clearModelCalls: async () => (await request<{ cleared: number }>("DELETE", "/model-calls")).data,
  /** Newest first. */
  alerts: async (q: AlertQuery, signal?: AbortSignal) => {
    const params = new URLSearchParams();
    for (const v of q.status ?? []) params.append("status", v);
    for (const v of q.level ?? []) params.append("level", v);
    if (q.station_id) params.set("station_id", q.station_id);
    if (q.limit) params.set("limit", String(q.limit));
    const qs = params.toString();
    return (await get<{ alerts: Alert[] }>(`/alerts${qs ? `?${qs}` : ""}`, signal)).alerts;
  },
  inspections: async (status: InspectionStatus | "", signal?: AbortSignal) =>
    (await get<{ inspections: Inspection[] }>(`/inspections?limit=500${status ? `&status=${status}` : ""}`, signal)).inspections,
  inspection: (id: string) => get<InspectionDetail>(`/inspections/${enc(id)}`),
  correctInspection: async (id: string, body: { status: InspectionStatus; reason: string; reviewer: string; base_revision: number }) =>
    (await request<InspectionDetail>("POST", `/inspections/${enc(id)}/revisions`, body)).data,
  occurrences: async (status: OccurrenceStatus | "", signal?: AbortSignal) =>
    (await get<{ occurrences: Occurrence[] }>(`/occurrences?limit=500${status ? `&status=${status}` : ""}`, signal)).occurrences,
  occurrence: (id: string) => get<OccurrenceDetail>(`/occurrences/${enc(id)}`),
  correctOccurrence: async (id: string, body: { status: "confirmed" | "rejected" | "uncertain"; reason: string; reviewer: string; base_revision: number }) =>
    (await request<OccurrenceDetail>("POST", `/occurrences/${enc(id)}/revisions`, body)).data,
  setAlert: async (id: string, action: "acknowledge" | "close") =>
    (await request<Alert>("POST", `/alerts/${enc(id)}/${action}`)).data,
  alertClipUrl: (id: string) => `${BASE}/alerts/${enc(id)}/clip`,

  videos: () => get<Video[]>("/videos"),
  uploadVideo: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return (await request<Video>("POST", "/videos", form)).data;
  },
  videoFileUrl: (id: string) => `${BASE}/videos/${enc(id)}/file`,
  deleteVideo: async (id: string) => void (await request("DELETE", `/videos/${enc(id)}`)),

  procedures: () => get<Procedure[]>("/procedures"),
  saveProcedure: async (p: Procedure) => (await request<Procedure>("PUT", `/procedures/${enc(p.id)}`, p)).data,
  deleteProcedure: async (id: string) => void (await request("DELETE", `/procedures/${enc(id)}`)),

  /** null when the video has no labels yet (404). */
  labels: async (videoId: string, signal?: AbortSignal): Promise<Labels | null> => {
    try {
      return await get<Labels>(`/videos/${enc(videoId)}/labels`, signal);
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) return null;
      throw e;
    }
  },
  saveLabels: async (videoId: string, labels: Omit<Labels, "updated_at">) =>
    (await request<Labels>("PUT", `/videos/${enc(videoId)}/labels`, labels)).data,

  assistConfig: () => get<AssistConfig>("/assist/config"),
  setAssistConfig: async (patch: { provider?: AssistProviderName; providers?: Partial<Record<AssistProviderName, AssistProviderPatch>> }) =>
    (await request<AssistConfig>("PUT", "/assist/config", patch)).data,
  /** One tiny call to the provider; uses the account's quota. */
  assistTest: async (provider: AssistProviderName) => (await request<AssistTest>("POST", "/assist/test", { provider })).data,
  /** Draft a graph for review; never saves or deploys. 502 = the provider failed. */
  assistDraft: async (goal: string, provider: AssistProviderName, signal?: AbortSignal) =>
    (await request<AssistDraft>("POST", "/assist/draft", { goal, provider }, { signal })).data,

  labelSummaries: () => get<LabelSummary[]>("/labels"),
  prototypes: () => get<PrototypeSet[]>("/prototypes"),
  teach: async (req: TeachRequest) => (await request<LearningJob>("POST", "/learning/teach", req)).data,
  benchmark: async (req: LearningRequest) => (await request<LearningJob>("POST", "/learning/benchmark", req)).data,
  learningJobs: (signal?: AbortSignal) => get<LearningJob[]>("/learning/jobs", signal),
  learningJob: (id: string, signal?: AbortSignal) => get<LearningJob>(`/learning/jobs/${enc(id)}`, signal),
  /** Draft step segments for one video with a vision model; never saved by itself. */
  draftLabels: async (req: DraftRequest) => (await request<LearningJob>("POST", "/learning/draft", req)).data,
  cancelJob: async (id: string) => (await request<LearningJob>("POST", `/learning/jobs/${enc(id)}/cancel`)).data,

  startRun: async (req: RunRequest) => (await request<Run>("POST", "/runs", req)).data,
  runs: () => get<Run[]>("/runs"),
  run: (id: string, signal?: AbortSignal) => get<Run>(`/runs/${enc(id)}`, signal),
};

export function errorText(e: unknown): string {
  if (e instanceof ApiError) return e.status ? `${e.status}: ${e.message}` : e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}
