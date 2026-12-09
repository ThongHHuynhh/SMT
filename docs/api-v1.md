# API v1 contract

Base: `http://localhost:8000/v1`. JSON everywhere except file upload and video download.
Errors: `{"detail": "..."}` or, for graph problems, `{"detail": {"issues": [Issue]}}` with HTTP 422.
The web UI is served from `/` when `frontend/dist` exists. Dev: Vite on `:5173` proxies `/v1` to `:8000`.

Status column: **live** = exists now, **A2** = built this round.

## Shapes

```ts
type Issue = { severity: "error" | "warning"; message: string; node_id: string | null };

type Graph = {                       // stored graph JSON (schema_version 1)
  schema_version: 1; name: string;
  nodes: { id: string; type: string; params: Record<string, unknown>;
           position?: { x: number; y: number }; ui?: Record<string, unknown> }[];
  edges: { source: string; source_port: string; target: string; target_port: string }[];
  ui?: Record<string, unknown>;
};

type NodeType = {                    // one entry of GET /nodes
  type: string; stage: "input" | "preprocess" | "inference" | "logic" | "result";
  title: string; description: string;
  inputs: Port[]; outputs: Port[];
  params_schema: JSONSchema;         // Pydantic JSON Schema: build the inspector form from it
  side_effect: "none" | "external"; stateful: boolean; deprecated: boolean;
};
type Port = { name: string; type: string; required: boolean; description: string };

type Video = { id: string; name: string; size_bytes: number; duration_s: number;
               fps: number; width: number; height: number; frames: number; added_at: string };

type Procedure = { id: string; name: string; description: string;
                   steps: { id: string; name: string; description: string }[] };

type Labels = { video_id: string; procedure_id: string; role: "demo" | "test";
                segments: { step_id: string; start_s: number; end_s: number }[];
                updated_at: string };

type RunStatus = "queued" | "running" | "done" | "failed";
type Run = { id: string; status: RunStatus; progress: number;   // 0..1
             video_id: string; graph: Graph; stride_s: number; max_side: number | null;
             store_events: boolean; created_at: string; error: string | null;
             summary: Record<string, unknown> | null; ticks?: Tick[] };  // ticks only on GET /runs/{id}
type Tick = { ts: number;                                       // seconds from video start
              nodes: Record<string, { status: "ok" | "skipped" | "failed" | "preview_blocked";
                                      ms: number; message: string }>;
              outputs: Record<string, Record<string, unknown>> };  // node_id -> port -> summary
```

Output summaries in `Tick.outputs` (by port type):
`clip` → `{frames, t_start, t_end, width, height}`; `signal` → `{value, score}`;
`events` → `[{category, ts, score, observed_action, expected_action, subject, track_id, zone_id}]`
(state checks also carry `verification`, `question`, `answer`, `error`);
`embedding` → `{dim, encoder}`; `action_scores` → `{label, unknown, top: [{step_id, score}]}`;
`points` → `{frames, points, subjects, tracks}` (counts and the subjects and track ids seen);
`count` → `{value, groups, window_s}`;
`pose` → `{model, frames: [{ts, people: [{body, left_hand, right_hand}]}]}` where each part is
`null` or a list of `[x, y, confidence]` (x, y as shares of the camera frame; body: COCO 17
points, hands: 21 points; left/right are the person's own sides).
`detections` → `{model, frames: [{ts, boxes: [{label, score, box}]}]}` where `box` is
`[x0, y0, x1, y1]` as shares of the camera frame and `score` is `null` for models without scores.
`crops` → `{items: [{trigger, trigger_ts, frame_ts, width, height}]}` (trigger = event category);
`answers` → `[{question, text, error, model, trigger_ts, frame_ts, latency_s}]`;
`box_embeddings` → `{model, frames, boxes, dim}` (counts only).

## Endpoints

| Method | Path | Body / query | Returns | Status |
|---|---|---|---|---|
| GET | `/nodes` | | `{stages, port_types, nodes: NodeType[]}` | live |
| GET | `/models` | | `{functions: {pose: Model[], video_embed: Model[], detect: Model[], ask_image: Model[], image_embed: Model[]}}`; Model = id, function, title, licence, source, extra, installed, notes, settings | M0 |
| GET | `/packs` | | `[{id, title, description, details, monitor, default_name}]`; monitor = safety, action or procedure | W10 |
| POST | `/packs/{id}/add` | `{graph, name}` | `{graph, added, reused, changed}`: the graph with the pack added (not saved); node ids added, shared nodes reused, nodes whose params or rules changed. 404 unknown pack; 422 bad name, name used by a group already, or a broken pack | W10 |
| POST | `/graphs/validate` | `Graph` | `{valid, issues: Issue[], hash}` | live |
| GET | `/graphs` | | `{name, title, updated_at}[]` | A2 |
| GET | `/graphs/{name}` | | `Graph` | A2 |
| PUT | `/graphs/{name}` | `Graph` (may be invalid; saved as draft) | `Graph` | A2 |
| DELETE | `/graphs/{name}` | | 204 | A2 |
| GET | `/deployments` | | `{active_revision, revisions: Summary[]}`; Summary = deployment without `graph`, plus `graph_name` (the graph title) | live |
| GET | `/deployments/active` | | Deployment (404 if none) | live |
| GET | `/deployments/{revision}` | | Deployment | live |
| POST | `/deployments` | `{graph, note}` | 201 new / 200 unchanged / 422 issues | live |
| POST | `/deployments/rollback` | `{revision?: number}` | 201 / 404 | live |
| GET | `/events` | `limit, category (repeatable: any of), subject, track_id, zone_id, action, camera_id, station_id`; text filters are case-sensitive with `*` (any run) and `?` (one character); `[`, `]`, `\` refused (422) | event rows, newest first, with `subject`, `track_id`, `zone_id` | G1 |
| GET | `/alerts` | `status` (repeatable: open, acknowledged, closed), `level` (repeatable: warn, alert), `station_id`, `limit` (1–1000, default 100) | `{alerts: Alert[]}` newest first; Alert = `{alert_id, station_id, camera_id, deployment_revision, rule, level, message, status, category, subject, track_id, zone_id, observed_action, first_ts, last_ts, count, first_event_id, last_event_id, created_at, updated_at, acknowledged_at, closed_at}` | W4a |
| POST | `/alerts/{id}/acknowledge`, `/alerts/{id}/close` | | `Alert`; 404 unknown; acknowledge on a closed alert 409; repeating a change is a no-op | W4a |
| GET | `/alerts/{id}/clip` | | WebM video of the seconds before a new `alert`-level alert; 404 while it is being written, when it was recorded elsewhere (clips stay on the edge) or replaced by newer ones. `GET /alerts` rows carry `clip: bool` | W4c |
| GET | `/model-calls` | `source` (live, editor), `node_id`, `camera_id`, `run_id`, `limit` (1–500, default 100) | `{calls: Call[], stats: {kept, bytes, last_seq, dropped, max_calls, max_bytes}}` newest first; Call = `{seq, call_id, at, source, run_id, station_id, node_id, camera_id, frame_ts, model_id, prompt, answer, latency_s, error, truncated, sent, pictures, verdicts: [{node_id, verdict, value, reason}]}`. In memory only (newest 500 calls, 64 MB), gone on restart; `Cache-Control: no-store` | MC2 |
| GET | `/model-calls/{id}/pictures/{n}` | | JPEG of picture `n` sent to the model (at most 8 kept per call, 512 px); 404 when the call is gone; `no-store` | MC2 |
| DELETE | `/model-calls` | | `{cleared}`: forgets every kept call | MC2 |
| GET | `/camera-setup/open` | | `OpenCamera[]` = `{source, connected, closing, users: ("live"\|"editor")[], frames, reconnects, error, fps, size: [w, h] \| null, last_frame_age_s, opened_at, seconds, max_side}`; cameras open now (camera hub, edge only) | H1 |
| POST | `/camera-setup/open` | `{source, max_side?: 960}` | `OpenCamera[]`; opening one that is open changes nothing; 422 not a camera source, 409 still closing / video missing | H1 |
| POST | `/camera-setup/close` | `{source}` | `OpenCamera[]`; 409 while Live or an editor run reads it ("stop Live first") | H1 |
| GET | `/model-calls/{id}` | | one `Call`; 404 when gone; `no-store` | LW1 |
| GET | `/live/nodes` | | `{run_id, revision, running, seq, nodes: {id: {status, ms, message, summary, seq, picture}}}`: every node's newest state in the Live run (a node that skipped keeps its last); memory only, `no-store` | LW1 |
| GET | `/live/nodes/{id}/history` | `after` (seq), `limit` (1–600, default 60), `skipped` (false) | `{run_id, revision, node_id, type, asynchronous, seq, ticks: [{seq, ts, at, status, ms, message, inputs: {"<port> ← <node>.<port>": summary}, outputs: {port: summary}, rows: Row[]}]}` newest first, the last ~120 s; inputs are the outputs of the wired nodes on the same tick (async nodes: what was sent this tick; outputs: answers that came back this tick). 404 unknown node or no run | LW1 |
| GET | `/live/nodes/{id}/picture` | `side` (32–1280, default 640) | JPEG of the node's newest picture; 404 none | LW1 |
| GET | `/live/results` | `node` (repeatable), `limit` (1–1000, default 200) | `{run_id, revision, rows: Row[]}` newest first; Row = `{kind: event, observation, action, answer or count, label, verdict, value, reason, ts, camera, who, call_ids, node_id, seq, at}`, plus `event_id` / `observation_id` / `occurrence_id`; `call_ids` open in `/model-calls/{id}` while kept | LW1 |
| GET | `/metrics` | – | saved metric definitions | G4 |
| GET, PUT, DELETE | `/metrics/{name}` | `{name, title, where, measure, field_name, period, group_by}` | definition (PUT: name must match the URL) | G4 |
| GET | `/metrics/{name}/values` | `from`, `to` (ISO times, default last 24 h, at most 93 days), `station_id` | `{spec, unit, buckets: [{start, end, label, value, groups: [{name, kind: value|none|other, value}], events}], total, events_read, truncated, timezone}`; 422 for a broken stored definition | G4 |
| POST | `/metrics/query` | `{spec, from, to, station_id}` | as values, for an unsaved definition | G4 |
| GET | `/assist/config` | | `{provider, providers: {local, anthropic, openai, claude_cli, codex_cli: {title, model, timeout_s, base_url?, key?: saved|env|none, key_env?, login?}}}`; keys are never returned | G6 |
| PUT | `/assist/config` | `{provider?, providers?: {<name>: {model?, base_url? (local only), login?, timeout_s?, api_key? ("" removes)}}}` | as GET; 422 never echoes the body | G6 |
| POST | `/assist/test` | `{provider?}` | `{ok, provider, model?, reply?, error?, elapsed_s}` (one tiny call; uses quota) | G6 |
| POST | `/assist/draft` | `{goal (1-4000 chars), provider?}` | `{id, ok, goal, provider, model, rounds, summary, graph, metrics, todo, review, problems, warnings, error, elapsed_s, created_at}`; never saves or deploys; 502 if the provider fails on the first reply | G6 |
| GET | `/assist/drafts/{id}` | | stored draft: result, messages, replies, system prompt hash | G6 |
| GET | `/live` | – | `{running, revision, started_at, error, camera, stats, last_seq, config}` | F6 |
| PUT | `/live/config` | `{source, max_side=960, stride_s=0.5, autostart=false}`; source = camera index, `rtsp://`, `http(s)://` or `video:<id>` | status; restarts a running live run | F6 |
| POST | `/live/start`, `/live/stop` | – | status; start is 409 when nothing is deployed | F6 |
| GET | `/live/ticks` | `after` (seq), `limit` | `{run_id, ticks: [{seq, ts, nodes, outputs}], more, open_stays, views, last_seq}`; `views`: per node with a live view, what it shows now (Process recipe: `{recipe, steps, cycles: [{camera_id, cycle_id, current, done, missing, next, ...}], next, last_deviation, completed, verified}`) | F6, W9 |
| GET | `/live/frame.jpg`, `/live/stream` | – | latest frame (404 before the first); MJPEG stream | F6 |
| GET | `/videos` | | `Video[]` newest first | A2 |
| POST | `/videos` | multipart `file` | `Video` (201) | A2 |
| GET | `/videos/{id}/file` | supports `Range` | video bytes (for `<video>`) | A2 |
| DELETE | `/videos/{id}` | | 204 (also deletes its labels) | A2 |
| GET | `/procedures` | | `Procedure[]` | A2 |
| PUT | `/procedures/{id}` | `Procedure` | `Procedure` | A2 |
| DELETE | `/procedures/{id}` | | 204 | A2 |
| GET | `/videos/{id}/labels` | | `Labels` (404 if none) | A2 |
| PUT | `/videos/{id}/labels` | `Labels` without `updated_at` | `Labels`; 422 on overlap, out of range, unknown step | A2 |
| GET | `/labels` | | `{video_id, procedure_id, role, segments (count), updated_at}[]` | S1 |
| GET | `/prototypes` | | taught sets `{name, procedure_id, encoder_id, created_at, references: {step: count}, sources: [{video_id, windows}]}[]`; an unreadable set is `{name, error}` | S1 |
| POST | `/learning/teach` | `{name, graph_name, procedure_id, video_ids?, stride_s=0.5, max_side=640}` | `Job` (202); 422 when the graph has no embedding node or no demo videos are labelled | S1 |
| POST | `/learning/benchmark` | `{graph_name, procedure_id, video_ids?, stride_s=0.5, max_side=640}` | `Job` (202); 422 when the graph uses no taught set or no test videos are labelled | S1 |
| POST | `/learning/draft` | `{video_id, procedure_id, model=qwen3-vl-2b|qwen3-vl-2b-ollama, every_s=1 (0.25–10), smooth=3 (1–15), min_s=1 (0.1–60)}` | `Job` (202); result `{segments, samples, unreadable, model, every_s, seconds, raw}`; nothing is saved; 422 for an unknown video or procedure, a procedure without steps, or over 3600 sampled frames | S3 |
| GET | `/learning/jobs`, `/learning/jobs/{id}` | | `Job` = `{id, kind: teach|benchmark|draft, status: queued|running|done|failed|cancelled, progress, request, graph, created_at, started_at, finished_at, error, result}`; newest first | S1 |
| POST | `/learning/jobs/{id}/cancel` | | `Job`; a running job stops after its current frame and saves nothing | S1 |
| POST | `/runs` | `{video_id, graph? or graph_name?, stride_s=0.5, max_side=640, store_events=false}` | `Run` (202) | A2 |
| GET | `/runs` | | `Run[]` without ticks, newest first | A2 |
| GET | `/runs/{id}` | | `Run` with `ticks` | A2 |
| POST | `/devices` | `{station_id, name?}` | device + one-time `code` (201); cloud and all roles | S5 |
| GET | `/devices` | `?station_id=` | `{device_id, station_id, name, state: waiting|expired|enrolled|revoked, created_at, code_expires_at, enrolled_at, revoked_at, last_seen_at}[]` | S5 |
| POST | `/devices/{id}/revoke` | | device; its token is refused from now on | S5 |
| GET | `/stations` | | `{station_id, active_revision, graph_name}[]` | S5 |
| POST | `/stations/{id}/deployments` | `{graph, note?}` | `Deployment` (201; 200 when equal to the active one) | S5 |
| GET | `/stations/{id}/deployments` | | `{active_revision, revisions}` | S5 |
| POST | `/stations/{id}/deployments/rollback` | `{revision?}` | `Deployment` (201) | S5 |
| POST | `/edge/enroll` | `{code, station_id}` | `{device_id, station_id, name, token}`; 403 for an unknown, used or expired code or another station | S5 |
| GET | `/edge/whoami` | Bearer token | `{device_id, station_id, name}`; 401 unknown or revoked | S5 |
| GET | `/edge/deployment` | Bearer token, `?after=<revision>` | the station's active `Deployment` with header `X-Content-SHA256`; 204 when none or unchanged | S5 |
| GET | `/edge/prototypes/{name}` | Bearer token, `?have=<version>` | the taught set as one JSON bundle with header `X-Content-SHA256`; 204 when `have` is its version; 404 when the station's active deployment does not use it | S6 |
| POST | `/edge/events` | Bearer token, `{events: [event rows, at most 1000]}` | `{received, inserted, rejected: [{event_id, error}]}`; known ids are skipped; filed under the device's station | S5 |
| POST | `/edge/alerts` | Bearer token, `{alerts: [Alert rows, at most 1000]}` | `{received, stored, rejected: [{alert_id, error}]}`; a known alert takes the sent copy only when its `updated_at` is later; filed under the device's station | W4c |
| GET | `/sync` | | edge: `{enrolled, cloud_url, device_id, station_id, cloud_revision, local_revision, pending, pushed, rejected, last_pull_at, last_push_at, error, warning}`; edge and all roles | S5 |
| POST | `/sync/now` | | starts a sync round now (202) | S5 |

Runs execute one at a time in the background on the source clock (same as `vi run`).
Teach and benchmark jobs run on their own worker, one at a time, and share one GPU lock with
runs: a run waits (stays `queued`) while a job works, and the other way round. A job copies
the saved graph when it is queued. A teach job replaces a set of the same name, like `vi teach`.
`store_events=false` runs in preview mode: nothing is written to the event database.
