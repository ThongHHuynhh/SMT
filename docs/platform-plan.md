# Visual intelligence platform plan

Goal: one platform where a new procedure is taught and monitored by changing data only (graph JSON, recipe, demo videos), never code.
It runs as a local edge PC next to the camera plus an AWS control plane.
This plan wraps the phases in [build-plan.md](build-plan.md). Its recognition gate (P2) still decides whether the product works at all.

Decisions taken (2026-11-30): hybrid edge + cloud, copy EyeQ's pattern into a new repo, visual node editor.
Decisions taken (2026-12-01): models are swappable nodes; monitoring is general, not per use case: every
question (count, cycle time, missed step, idle, safety) is built from general detectors, events, logic
nodes and metrics, configured in the editor (section 2b). Counting is one metric, not a feature.
Decisions are explicit rules and state machines, not a trained decision model: they need no per-station
training data, give the same output for the same input, and every event can be traced to its cause.
Learning stays in perception (detector nodes). To make setup as easy as a trained model, an LLM drafts
the graph from a plain-language goal and a person reviews it before deploy (G6); the deployed rules run
without the LLM.
Decisions taken (2026-12-01, G5 review): one node per function (a function block) with a Model
setting, as AI_CORE does (`inference.prompted` in EyeQ); models are catalogue entries behind it
with licence and source (M0). G5 runs a text-prompted detector, DINOv2 example matching and a small
local VLM (Qwen3-VL-2B via Ollama) as separate blocks; no frames to a cloud VLM unless a deployment
turns it on; detector benchmark labels are yes/no per frame in a CSV.
Decisions taken (2026-12-01, later): the platform is not factory-only. The same detectors, events, logic
and metrics must serve shops and public spaces (section 2c). Events are domain-neutral: subject (what),
track_id (which one), zone_id (where); factory fields (recipe, cycle, product) stay optional.

## 1. What to copy from EyeQ and what to change

| EyeQ idea | Where in EyeQ | In this platform |
|---|---|---|
| A node is one decorated function with typed ports and params | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\libs\workflow\src\registry.py:535` | Copy. Add `rate` and `state` to the node spec (section 3). |
| Port types checked on wiring, `any` matches all | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\libs\workflow\src\registry.py:590` | Copy, with video port types (section 2). |
| Catalogue served by API, editor palette built from it | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\libs\workflow\src\registry.py:579` | Copy. The React node editor reads `GET /nodes`. |
| Preview vs deployed run, external effects only when deployed | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\libs\workflow\src\engine.py:437` | Copy. |
| Deployment = graph JSON + revision + hash, old revisions kept for rollback | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\deployments\active.json` | Copy. Add recipe and model versions to the hash. |
| Retired nodes stay registered as deprecated so old graphs still load | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\libs\workflow\src\registry.py:26` | Copy. |
| Settings marked live or restart | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\settings_catalog.py` | Copy. |
| Graph runs once per frame or trigger | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\libs\workflow\src\engine.py:692` | Change. Run once per tick over a time window. |
| Latest frame is always a JPEG | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\Docs\Architecture.md` | Change. Raw frames in a ring buffer. JPEG only for the UI stream. |
| Node files up to 3,441 lines | `C:\Users\Thong.Huynh\dev\EyeQ\AI_CORE\V3\src\libs\workflow\src\nodes\result_nodes.py` | Change. One node family per module. |
| Windows installer, single process | `C:\Users\Thong.Huynh\dev\EyeQ\ABI.EyeQ.Deployment` | Change. Linux Docker images for edge and cloud. |

## 2. Data shapes (define first, everything else uses them)

| Port type | Payload | Produced by |
|---|---|---|
| `clip` | camera_id, t_start, t_end, frames (N x H x W x 3 uint8), timestamps | Window node reading the ring buffer |
| `embedding` | encoder_id, vector or sequence, clip time range | Encoder node (built: V-JEPA 2, baseline) |
| `action_scores` | time, ranked (step_id, score), raw label, unknown flag | Matcher node (built) |
| `pose` | per tracked frame: people with COCO-17 body and 21-point hands, shares of the camera frame | Pose nodes (built: RTMW, MediaPipe) |
| `points` | named points per frame (e.g. right wrist of person 0, box centre of object 3) | Point picker node; feeds zones |
| `detections` / `tracks` | bbox, label, score, track_id | Detector and tracker nodes |
| `process_state` | cycle_id, current step, expected next, completed, missing | Process engine node |
| `events` | the event schema from spec section 14, plus `subject` (what: "hand:right", "object:pcb") and `zone_id` | Every detector, logic and VLM node |
| `count` | counter id, totals by status (conforming, nonconforming, uncertain) | Counter node |
| `trigger`, `boolean`, `records`, `image`, `any` | Same as EyeQ | Various |

An **event filter** (category + optional subject, zone_id, step id) is the one way logic nodes and
metrics select events. Every logic node and every metric takes filters, never a hard-coded event type.

Assets, all versioned and immutable once published:

| Asset | Content | Stored as |
|---|---|---|
| Pipeline template | Graph JSON (nodes, params, wires) | JSON |
| Recipe | Steps, transitions, conditions, thresholds (spec section 9) | JSON validated by Pydantic |
| Prototype set | Embeddings per step, encoder_id, source clips | `.safetensors` + JSON index |
| Model | Checkpoint id, version, license, precision | Model registry entry |
| Deployment | Station id, template revision, recipe version, model versions, hash | JSON with revisions |

## 2b. General model: detectors → events → logic → metrics

```
Camera → detectors ──────► events ───────► logic nodes ──────► metrics
         zones, hands,      zone_entered,    counter, timer,     per hour / shift / day:
         steps, objects,    step_completed,  idle, rule,         count, rate, duration
         state checks       state_true …     process engine      (p50, p95), share of time
```

| Question | Built from (no new code per question) |
|---|---|
| Products per day | counter(filter: "product finished") → metric count per day. "Finished" = zone event, last step or state check |
| Cycle time | timer(start filter, end filter) → metric duration p50/p95 |
| Missed or wrong-order step | process engine over step events, against the recipe |
| Idle time | idle(filter, N seconds) → metric share of time |
| Hand in a forbidden area | zone(hand points) → rule → alert event |
| "Is the cover on?" | state check node at a checkpoint event → verification event |

What the user gives per detector (all one-shot or prompt, never per-product training):

| Detector | User gives | Status |
|---|---|---|
| Zones (enter, exit, dwell) | Polygon drawn on a camera frame | Built (G2) |
| Hands and body | Nothing | Built (P1) |
| Steps | 1–5 labelled demo videos; later drafted from a prompt (F4) | Built (F3), accuracy not measured |
| Motion in an area | Area + threshold | Built (motion + crop) |
| Objects ("screw", "PCB") | Text prompt | Built (G5b), accuracy not measured |
| One specific item among similar ones | 1–5 example crops | Built (G5d, DINOv2), crops added with `vi examples add`; similar-item accuracy not measured |
| State checks (question about a picture) | Question text + checkpoint event | Built (G5c): yes/no, number, choice or text answers; accuracy not measured |

Labels are only needed for steps (demo videos) and for measuring accuracy (true count per hour or
true step times on test videos). Production logs can be the reference for counts.

## 2c. Other domains: shops and public spaces (later, after M1)

| Need | Built from | New pieces |
|---|---|---|
| Visitors, occupancy, queue length, waiting time | person detector + tracker → zones and lines → counter, timer → metrics (unique track_ids, concurrent tracks) | Person tracking node (track_id), line-crossing in G2, "distinct" and "concurrent" aggregations in G4 |
| Restricted area, after-hours entry, loitering | zones + dwell + time-of-day rule | Time window in rules (G3) |
| Theft-related *actions*: item concealed, item not scanned at self-checkout, unpaid goods leaving through the exit | few-shot action recognition (F3 pattern), objects (G5), zones, rules chaining events of one track_id | Per-track event sequences in the process engine (F5) |

Limits for these uses (apply before any retail or public deployment):
- Detect actions and events, never "suspicious-looking" people: no appearance, clothing, age, gender,
  ethnicity or emotion inputs to any alert.
- No face recognition or identification. Tracks are anonymous and expire; faces are blurred in stored
  evidence clips.
- Every theft or security alert goes to a person for review (event `review_status`) before anyone acts;
  the system never accuses, blocks or reports on its own. Measure false alerts per day and per track.
- Legal check per country before deployment (data protection law; EU AI Act limits on biometric
  identification and person risk scoring in public spaces), signage, retention limits.

## 3. Engine design

| Task | Current state / problem | Recommended state / solution | Next step |
|---|---|---|---|
| Time | EyeQ runs the whole graph per frame. Video actions need 2 s windows at 0.5 s stride. | Camera thread fills a ring buffer and never waits. A scheduler ticks the graph every stride (default 0.5 s). The window node reads the last N seconds from the buffer. | Build in F1. |
| Node rate | All nodes run each pass. | Node spec gets `rate`: `tick` (default), `frame` (counter, motion) or `async`. | Partly built: `every_tick` and `asynchronous` (G5a) on the node spec. |
| State | EyeQ marks state with decorators. Process engine and counter hold long-lived state. | Node spec gets `state=True`. The engine owns a state object per node, resets it on redeploy, and snapshots it for crash recovery. | Build in F1. |
| Slow nodes | A VLM call takes seconds and must not stall the tick. | `async` nodes submit to a worker pool and emit their result as an event on a later tick. | Built in G5a (`AsyncPolicy`). |
| Teach | Teaching is a batch job, not a stream. | Teach is a job made of the same nodes, run over files by a job runner. No second engine. | Build in F4. |
| Business logic | Must stay testable without models. | Process graph executor, counter and rule executor are pure functions. Their nodes are thin wrappers. | Build in F5. |

## 4. Edge and cloud split

```
Camera → Edge PC (Ubuntu, NVIDIA GPU, Docker)
           ring buffer → graph engine → encoder → matcher → process engine → events
           local DB + evidence + live UI          works offline
              │ outbound HTTPS only
              ▼
         AWS control plane
           registry (templates, recipes, models) · teach jobs on GPU · analytics · node editor UI
```

| Task | Current state / problem | Recommended state / solution | Next step |
|---|---|---|---|
| Code | Two places to run. | One repo, one image per role. `ROLE=edge`, `cloud` or `all` (dev and offline sites). | F0 |
| Live inference | Streaming 1080p 30 FPS to AWS costs bandwidth and adds lag. | Edge only. Video never leaves the site unless an evidence clip is configured to upload. | F6 |
| Teaching | VLM + encoder need more than 6 GB of GPU memory. | AWS GPU worker (g5 or g6 instance, A10G or L4, 24 GB) runs teach jobs from a queue. Edge PC can teach too if its GPU is large enough. | F8 |
| Config sync | Edge needs graphs, recipes, models. | Edge pulls deployments by revision. Downloads are checked against the hash before switching. The old revision stays for rollback. | F8 |
| Event sync | Network drops in factories. | Edge writes events to a local outbox table and pushes in batches. The cloud upserts by event_id, so a resend creates no duplicates. | F8 |
| Storage | Two backends. | Interfaces with two adapters each: blob (local disk / S3), DB (SQLite on edge / RDS Postgres in cloud via SQLAlchemy + Alembic), queue (in-process / SQS). | F1 for interfaces, F8 for AWS adapters. |
| Device identity | Edge must prove who it is. | Enrollment issues a device token per station. Edge calls the cloud with it. mTLS later. | F8 |
| AWS hosting | Spec bans Kubernetes. | Start with ECS (API, UI) + one GPU EC2 worker + S3 + RDS. Infrastructure as code from day one. | F8 |
| Privacy | Workplace video. | Face blur before any upload. Retention per site. Spec section 21 limits stay. | F8 |

## 5. Roadmap

Status 2026-12-01. Done = committed with tests and a Codex audit.

| ID | Slice | Status | Depends |
|---|---|---|---|
| F0 | Repo, CI, Docker, settings | Done (556e262) | — |
| F1 | Platform core: types, registry, graph, tick engine, buffer, deployments, event DB, API, CLI | Done (ed5da7d..c51271d) | F0 |
| A2 | Video library, labels, graph library, background runs | Done (b899cd9) | F1 |
| F3 | Model nodes, prototypes, matcher, action events, teach and benchmark CLI | Done (d3b879e); accuracy gate open | F1 |
| F7 | Web UI: node editor, run timeline, label tool, deployments, events | Done early (f9f338e) | F1 |
| P1 | Hand and body tracking nodes, skeleton overlay | Done (a26104a) | F1 |
| F2 | Real data: record and label procedure A | Waiting on user | — |
| G1 | Generic events: subject and zone fields, event filter | Next | F1 |
| G2 | Zones: polygon editor, point picker, zone events | Planned | G1, P1 |
| G3 | Generic logic: counter, timer, idle, rule | Planned | G1 |
| F6 | Live camera and edge runtime | Planned | G3 |
| G4 | Metrics: definitions, aggregation API, metrics page | Planned | G3 |
| F5 | Process engine: recipe, cycles, missing and wrong-order steps | Built (local) | G3, F3 gate |
| M0 | Function blocks: one node per function, Model setting, model catalogue (`vi models`, `/v1/models`) | Built (local) | F3, P1 |
| G5 | Async nodes, object detector, VLM state check, example match (G5a–G5d) | Confirmed 2026-12-01, next after M0 | M0, licence check |
| F4 | Teach from a prompt: VLM drafts step labels on demo videos | Built (local), accuracy on real videos not measured | F3 gate, G5 |
| G6 | Graph from a description: LLM drafts nodes, wires, zones and metrics; person reviews | Built (real-model checks pending) | M1 (G2, G3, G4) |
| F8 | AWS control plane | Planned | F6 |
| F9 | Generalization: procedures B and C by config only | Planned | G4, F5, F8, G6 |

```
G1 ─► G2 (zones) ─┐
  └─► G3 (logic) ─┼─► F6 (live) ─► F8 (cloud) ───┐
                  └─► G4 (metrics) ─► G6 (draft) ┼─► F9
F2 (data) ─► F3 gate ─► F5 (process engine) ─────┘
M0 (blocks) ─► G5a (async) ─► G5b (objects) ─► G5c (state checks) ─► G5d (example match)
                                       └─► F4 (teach from prompt, also needs the F3 gate)
```

**Milestone M1, "products per day, cycle time and idle time on one real station":** G1 + G2 + G3 + F6 + G4.
Needs no video labels. F2 and the F3 gate run in parallel; F5 follows once steps are accurate enough.

Source of truth for totals is the event table, never node state: a restart loses no counts.

### G1. Generic events (built 2026-12-01)
- [x] Files: `backend/app/platform/types.py`, `backend/app/platform/filters.py`, `backend/app/storage/events.py`, migration `0002`, `backend/app/api/routes.py`, `backend/app/cli.py` (`vi db-downgrade`), Events page
- [x] Change: `Event.subject`, `Event.track_id`, `Event.zone_id` (nullable); zone, idle and duration categories; `EventFilter` (categories, subject, track_id, zone_id, action, camera_id; `*` and `?` patterns) with `matches(event)` and the same meaning in SQL; `/v1/events` filters by it; Events page subject and zone filters
- [x] Compatibility: new columns nullable, old rows read as null. An older release does not start on schema 0002 (its migration list lacks it): to go back, stop the server, run `vi db-downgrade 0001 --yes` with this release, then start the older one. Event text that the DB cannot compare like Python (control or unassigned characters, longer than the column) is refused when the event is created
- [x] Verify: stored vs in-graph filtering agree on 16 filters; PostgreSQL LIKE form checked on SQLite with case-sensitive LIKE; migration up, down, up on a file DB; API and browser checks
- [ ] Moved to G3: editor widget for filter params (until then the editor shows the filter as JSON)

### G2. Zones (built 2026-12-01)
- [x] Files: `backend/app/logic/tracking.py`, `backend/app/logic/zones.py`, `backend/app/nodes/zones.py`, `frontend/src/editor/ZoneEditor.tsx`, `frontend/src/lib/zones.ts`, Run page overlay, example graph `zones-hands`
- [x] Change: port type `points`; `select.pose_points` (pose → hand centres, wrists, body centre, head, with a track id per person from a greedy nearest-neighbour tracker); `logic.zones` (polygons → zone_entered / zone_exited / zone_dwell with subject, track and zone; edge dead band `margin` plus N-frame hysteresis; lost points exit); zone editor dialog (draw and drag corners on a frame of an uploaded video); Run page fills a zone while occupied
- [x] Verify: 27 backend + 6 frontend zone tests; live on the desk video: events land on the zone edge crossings (drawn frames checked), dead band cut edge flicker re-entries 8 → 2 and events 54 → 40, one person track over 49.5 s (torso anchor; a whole-body anchor gave 4 ids); zone node 0.1 ms per tick; UI walked and measured (dialog fixed across states, native modal: focus stays in, keys do not reach the graph editor, also in StrictMode dev; Run overlay matches events). Codex: 2 high + 7 medium + 1 low fixed, re-check found 2 medium in the fixes, fixed
- [ ] Not done: line crossing (planned with person tracking for shops), item count accuracy (needs a desk video where glasses go to one spot, with a hand count)

### G3. Generic logic (built 2026-12-01)
- [x] Files: `backend/app/logic/rules.py`, `backend/app/nodes/logic.py`, editor filter widget (`frontend/src/lib/eventFilter.ts`, Inspector), count lane, example graph `desk-station` (M1)
- [x] Change: port type `count`; `logic.counter` (filter, since start or moving `window_s`, `group_by`, `min_gap_s` against double counts, `alert_at` → rule_triggered); `logic.timer` (start and end filters paired by track / subject / zone / any, `max_s` → duration_measured with seconds); `logic.idle` (no matching event for N s → idle_started, idle_ended); `logic.threshold` (score or a number in evidence vs a limit → rule_triggered); `logic.merge_events` (up to 4 streams into one). Calendar periods (hour / shift / day) moved to G4 metrics over stored events, so a restart loses no counts
- [x] Robust to late and repeated events: counter keeps counted times for `min_gap_s`, timer keeps its start against older events, idle decides on a watermark (`late_s`, default 2 s); nodes marked `every_tick` run even when their source skipped, so windows, timeouts and idle keep time
- [x] Verify: 28 unit tests on plain events (late, repeated, restart, skipped source); Codex: 4 high + 9 medium + 1 low fixed, re-check 3 medium fixed; desk video through the API: placements 20 → 14 with min_gap_s 1 s (both hands for one placement), 19 cycle times, logic nodes under 0.1 ms per tick; editor filter widget walked in the browser (field height fixed, bad pattern marked, validate message), count lane on the Run page
- [ ] Not done: count accuracy needs a desk video with a known number of placements

### F6. Live camera and edge runtime (built 2026-12-01, part)
- [x] Files: `backend/app/runtime/sources.py` (CameraSource), `backend/app/runtime/live.py` (LiveManager), `backend/app/api/live_routes.py`, `frontend/src/pages/LivePage.tsx`
- [x] Change: camera source for a USB index, rtsp:// or http(s):// stream, or `video:<id>` (a library video played as a camera; raw file paths refused); wall-clock times, never backwards; reconnect with 1 s to 10 s waits; camera_disconnected and camera_reconnected events. Live manager runs the active deployment in deployed mode (events stored), restarts itself on a new deployment (checked every 2 s, also catches CLI deploys), keeps the last 600 ticks, can start with the server (`autostart`). API `/v1/live` (status, config, start, stop, ticks, frame.jpg, MJPEG stream). Live page: camera view with zones and skeleton, counts, recent events, status. Not on a cloud-only server
- [x] Unattended: camera opens and reads in its own thread with 5 s stream timeouts; frame times on a steady clock; buffer capped; frames keep one size; failed starts, dead camera threads and new deployments restart it; failing nodes shown; a stuck run is parked and blocks the next start. The Live page fetches frames one at a time (no open stream delays shutdown) and resets on a new run
- [x] Verify: 17 live tests (paced file camera, missing camera, reconnect events, backwards clock, size change, retry until deployed, dead camera thread, stop speed, stale ticks); browser: layout identical stopped / running / failing / stopped; soak on the desk graph (RTMW): see Measured in HANDOFF. Codex: 4 high + 9 medium, re-checks 1 high + 7 medium, all fixed
- [ ] Not done: local outbox (with F8 sync), engine state snapshot (counts come from stored events, so a restart loses none; timer and idle state restart empty), more than one camera per station
- [ ] Verify: live (file-as-camera gives the same events as an offline run; unplug and replug recovers), perf (8 h soak with flat memory, frame drops and tick lag recorded)

### G4. Metrics (built 2026-12-01)
- [x] Files: `backend/app/metrics/` (calendar, compute, library), `backend/app/api/metrics_routes.py`, `backend/app/storage/events.py` (`between`), `frontend/src/pages/MetricsPage.tsx`, `frontend/src/lib/metricsChart.ts`, examples in `configs/metrics`
- [x] Change: metric definition (event filter, measure count / distinct_tracks / sum / mean / p50 / p95 / max / share_of_time, period hour / shift / day, split by zone / subject / track / action / camera / station, up to 8 groups then "other"); periods by recorded time on the site calendar (`VI_TIMEZONE`, `VI_SHIFTS`; DST-safe); `/v1/metrics` (list, get, put, delete, values, query); Metrics page (definition editor, 24 h / 7 d / 30 d, total tiles, column chart with hover tooltips, table). Logic nodes now name their events (action = node name) and the counter emits one `counted` event per item, so metrics count what the counter counted
- [x] Verify: 18 metric tests (shift rules, overnight shift, 25-hour day, every measure, clipped share of time, groups, stored events by recorded time, API, bad calendar); browser on a seeded day of events: layout identical across 5 states, tooltip, table, new metric saved. Chart colour validated (dataviz validator, light and dark). Codex: 1 high + 9 medium + 2 low, re-checks 4 medium (calendar clock changes), all fixed
- [ ] Not done: count error per hour against a real production log (needs the M1 desk recording)

### F5. Process engine (built 2026-12-05)
- [x] Files: `backend/app/logic/process.py` (pure `CycleManager`), `backend/app/nodes/process.py` (`logic.process`), Inspector recipe editor, example graph `cylinder-inspect`
- [x] Change: recipe as node params (ordered steps, optional, `max_repeats`, `timeout_s`, name); cycle manager over `action_started` / `action_completed` → `cycle_started`, `possible_missing_step`, `unexpected_action`, `rework_detected`, `product_completed` (verified / deviation), `process_interrupted`; recipe name and cycle id on every event. Built before the F3 gate on the user's request; checked on label-like event streams and on the toy video
- [x] Verify: 11 unit tests (order, skip, optional, out of order, unknown, rework, next cycle, timeout both ways, mid-recipe start, tick order, params, node reset) + end-to-end on a taught toy video
- [ ] Verify live: procedure A test videos (missing-step recall, deviation precision) once labelled

### M0. Function blocks (built 2026-12-01)
- [x] Files: `backend/app/models/catalog.py` (new), `backend/app/nodes/pose.py`, `backend/app/nodes/models.py`, `backend/app/api/routes.py` (`GET /v1/models`), `backend/app/cli.py` (`vi models`), Inspector model names (`frontend/src/lib/schemaForm.ts`, `x-option-labels`), example graphs
- [x] Change: `inference.pose` (MediaPipe hands / lite / full / heavy, RTMW lightweight / balanced / performance) and `inference.video_embed` (V-JEPA 2 ViT-L / H / g, colour + motion). A catalogue entry per model: id, title, licence, source, install extra, required modules, settings it uses, builder. The block's `model` setting lists the entries; settings a model ignores say so in their tooltip. The four per-model nodes are deprecated, not removed
- [x] Compatibility: saved and deployed graphs keep the deprecated nodes and run unchanged; the block builds the same model objects with the same cache keys (shared when both are loaded). Example graphs moved to the blocks (copied only when missing). Prototypes taught with an old node need teaching again with a block (pipeline hash); none exist yet. Rollback: before reverting, deploy a graph that uses only the old nodes (or roll back to a revision from before M0), and delete or edit any saved graph in `data/graphs` that uses `inference.pose` / `inference.video_embed` (including example copies seeded after M0); prototypes taught through a block must be taught again with the old node. The database is not touched
- [x] Verify: 22 block tests (schema choices, unknown model refused with the choices, same constructor arguments and one shared load with the old nodes at default and non-default settings, same output, baseline vectors identical, deprecated nodes hidden but compile, example graphs use blocks only, API and CLI); real RTMW on the desk video: old `model.rtmw` graph and new block graph give the same 146 events and 14 placements
- [ ] Not done: a one-click "replace with block" for old graphs in the editor. Every setting of the old nodes has a block setting (MediaPipe `hands`, baseline `size` included)

### G5. Object and state-check nodes (confirmed 2026-12-01)

Goal: detect and count objects by name ("glasses", "case") and answer yes/no questions about a frame
("is the case closed?"), set up by text or one example, with no training per product.

Decision: three models with separate jobs, not one. Image features are never sent to an LLM: an LLM
cannot read them without a trained projector, and that projector is what a VLM already is.
Note on names: "DINO" in Grounding DINO is a detector design; DINOv2 is an unrelated feature extractor.

| Job | Model type | Speed | Good at | Bad at |
|---|---|---|---|---|
| What and where | Open-vocabulary detector (text prompt → boxes) | 2–10 fps, every N frames | Boxes for zones, counting | Fine differences between similar items |
| "This exact item" | DINOv2 features vs 1–5 example crops | Per box, ms | Telling similar products apart | Finding objects on its own |
| Yes/no state | Small VLM (image + question → answer) | Seconds, async, on an event | Open questions about a crop | Counting, boxes, speed |

```
every tick (0.5 s):
 camera ─► buffer ─► inference.detect [Model: OWLv2 | G-DINO | Florence-2] ─► detections
            detections ─► select.detection_points (tracker, track_id) ─► points ─► logic.zones ─► events
            detections ─► inference.image_embed [Model: DINOv2-S | B] ─► logic.match_examples ─► relabelled
on an event (async, never blocks the tick):
 events ─► select.event_crops ─► inference.ask_image [Model: Qwen3-VL-2B via Ollama | ...]
        ─► worker pool (1 per GPU) ─► logic.answer_events ─► state_checked event, stamped at trigger time
unchanged:
 events ─► counter / timer / idle / metrics
 LLM (G6) sees text only: node catalogue, events, metrics
```

New blocks (each model block follows M0: one node, a Model setting, catalogue entries):

| Node | Kind | In | Params | Out |
|---|---|---|---|---|
| `inference.detect` | model block (OWLv2, Grounding DINO tiny, Florence-2) | `clip` (latest frame) | model, prompts, score threshold, every N frames, region | `detections` (box as share of frame, label, score) |
| `select.detection_points` | logic | `detections` | anchor (centre, bottom centre), labels to keep | `points` with track_id and subject `object:<label>` (reuses `CentroidTracker`, `backend/app/logic/tracking.py:24`) |
| `inference.image_embed` | model block (DINOv2 small, base) | `detections`, `clip` | model | one vector per box |
| `logic.match_examples` | logic | box vectors | example set id, min similarity | `detections` relabelled, or `unknown` |
| `select.event_crops` | logic | `events`, `clip` | trigger filter, crop (zone, subject box, whole frame) | crops stamped with the trigger time |
| `inference.ask_image` | model block, async (Qwen3-VL-2B via Ollama, any OpenAI-compatible vision server) | crops | model, question, timeout | answers (text, latency) |
| `logic.answer_events` | logic | answers | kind (yes/no, number, choice, text), expected answer, good range, good choices | `state_checked` (read as, verified / deviation / unknown, raw text, latency; numbers as `number` for metrics) or `state_check_failed` |

Tech to confirm (licence as published; "card tag" = the licence tag of the official Hugging Face repo,
read through the Hub API on 2026-12-01 at the pinned revision; the LICENSE files themselves are not
opened; open each LICENSE before a commercial release):

| Tech | Used for | Licence | Where to check | My check |
|---|---|---|---|---|
| OWLv2 `google/owlv2-base-patch16-ensemble` | `inference.detect` (default) | Apache-2.0 | huggingface.co/google/owlv2-base-patch16-ensemble | Card tag apache-2.0 at `cfd3195b` |
| Grounding DINO tiny `IDEA-Research/grounding-dino-tiny` | `inference.detect` | Apache-2.0 | huggingface.co/IDEA-Research/grounding-dino-tiny, github.com/IDEA-Research/GroundingDINO | Card tag apache-2.0 at `a2bb814d`; repo LICENSE not opened |
| Florence-2 base `florence-community/Florence-2-base` (0.23B) | `inference.detect` | MIT | huggingface.co/florence-community/Florence-2-base (conversion of microsoft/Florence-2-base, which needs `trust_remote_code` and fails on transformers 5) | Card tag mit at `00921df6`; Microsoft's repo tag mit too |
| Qwen3-VL-2B-Instruct | VLM for `inference.ask_image` | Apache-2.0 | huggingface.co/Qwen/Qwen3-VL-2B-Instruct | Card tag apache-2.0 at `89644892` |
| DINOv2 small / base `facebook/dinov2-*` | `inference.image_embed` | Apache-2.0 (was CC-BY-NC before 2023: use current weights) | github.com/facebookresearch/dinov2 | Card tags apache-2.0: small `ed25f3a3`, base `f9e44c81` |
| Ollama | Runs the VLM out of process, unloads it when idle | MIT | github.com/ollama/ollama | From memory, not checked |
| Hugging Face transformers | Runs detector and DINOv2 | Apache-2.0 | github.com/huggingface/transformers | Already a dependency (`pyproject.toml:30`) |
| Rejected: YOLO-World (GPL-3.0), YOLOE and Ultralytics YOLO (AGPL-3.0) | — | Copyleft, conflicts with section 7 question 3 | roboflow.com/model-licenses/yoloe, ultralytics.com/license | Seen |
| Not considered until their licences are read: DINOv3, SAM 3 (custom licences) | — | Unknown | — | — |

Every model is pinned by Hugging Face revision hash and recorded in the model registry entry
(checkpoint, revision, licence; section 2), so a deployment hash names the exact weights.

Slices, each with tests, a Codex audit and a browser check where UI changes:

| ID | Slice | Change | Verify |
|---|---|---|---|
| G5a | Async nodes (built 2026-12-01) | `AsyncPolicy` on the node spec; `backend/app/platform/async_jobs.py`: one daemon worker thread per engine runs jobs oldest first; each tick first takes a node's finished jobs (also without new input), then hands over the new one; results and failure reports come out in submission order per node, in the same or a later tick, stamped by the node with their trigger time. A job running or finishing past `timeout_s` (from its start; a node `timeout_s` param overrides; checked at compile time) is a timeout: it is dropped and only its own worker is replaced, so the jobs behind it keep running; while 2 abandoned calls (timed out, or cut off by a reset) still run, no new worker starts and waiting and new jobs are refused; a late result of an abandoned call is thrown away, not stored. A refusal (full queue, stuck calls), a crash or a non-list output is never silent: the node's tick status says so and the node's `on_failure` (when it has one) emits a report (after `close()` the node only shows "the engine is stopping"); a refused job's report waits behind older jobs (at most `max_pending` reports wait; past that one comes out at once, out of turn, rather than being lost). A skip shows as the node's status with its reason. Async nodes keep no state and output lists; a port no job filled stays absent, so nodes needing it skip. Reset and `close()` drop every queued job and its frames (a running call keeps its own until it returns); `close()` returns as soon as it gets the job lock (never held while a model runs), also while a tick or a job is stuck, and nothing async is emitted after it (a tick already past its last check may still finish). File runs, teaching and tests run jobs inside the tick with no timeout (`async_inline`, repeatable); the live runner uses the worker | 22 engine tests with a gated fake model and a fake clock (tick does not wait, drain before refusing, refused report in turn, crash, non-list output, skip reasons incl. alongside a new job, stuck job replaced and the next job still runs, late finish = timeout, stuck limit for new, moved and reset jobs, late results not kept, deferred reports bounded, empty output keeps downstream skipped, reset, close releases jobs, close during a job and during a stuck tick, inline, registration and compile rules incl. huge numbers, catalogue), stable over 25 runs; live test (worker on, closed on stop) |
| G5b | Object detector (built 2026-12-02) | `inference.detect` (3 catalogue models: OWLv2 default threshold 0.2, Grounding DINO tiny 0.3, Florence-2 no scores; up to 16 object names; at most `fps` new frames per tick, boxes mapped through crops), `select.detection_points` (one `CentroidTracker` per name, ids never reused after a source restart, a box without score counts as 1.0); boxes on Run and Live pages; `vi bench-detect template | run` runs each candidate over labelled frames, one model loaded at a time; example graph `desk-objects` (count glasses entering the spot). Measured on 4 desk frames at 960 px, laptop GPU: OWLv2 ~430 ms per frame, 818 MB peak, 5.2 s load; Grounding DINO ~650 ms, 2.0 GB, 1.9 s; Florence-2 ~420–580 ms for 3 prompts, 664 MB, 21.7 s. By eye: OWLv2 finds the glasses (0.61) and the case (0.27); Grounding DINO calls the glasses "glasses case" and misses the case; Florence-2 draws boxes for absent objects. Desk recording with `desk-objects` (OWLv2, 2 fps): 11 glasses placements vs 14 from the hand graph, true count unknown; detector tick p50 499 ms, at the limit of a 0.5 s stride | Per candidate: presence precision and recall on 50 desk frames labelled yes/no per prompt, fps, GPU MB next to the running graph. Then the desk recording: object count vs your count vs the hand count. Pick the detector from the numbers |
| G5c | VLM state check (built 2026-12-02) | `select.event_crops` (picture at trigger + delay, region of the camera frame, waits for its frame, oldest frame when it is gone) → `inference.ask_image` (async, `AsyncPolicy(max_pending=4, timeout_s=60)`, Model: Qwen3-VL 2B in process via transformers (default; deviation from the plan, Ollama not installed here) or via Ollama at `VI_VLM_URL`) → `logic.answer_events` (yes/no, number, choice, text); image input added to the local OpenAI-compatible provider (`backend/app/assist/providers.py`); answer shown in Events. Measured on the laptop: Qwen3-VL 2B loads in 22.6 s, 4.4 GB GPU peak, answers in 0.2–2.3 s. Desk video, `desk-check` file run: 14 checks for 14 arrivals in the spot, all "yes" (accuracy not measured). Pictures go out one per tick (oldest trigger first, up to 32 wait), so the async timeout applies per picture. Live, video as camera, 110 s: handing a picture to the worker takes 0.1 ms of the tick and answers come back in 0.3–1.6 s (34 answers, no errors); loading the model in process still slows the detector for two ticks (7.6 s and 2.2 s; it was 11.6 s before the model cache stopped holding its lock while loading), and with both models on the 6 GB GPU the detector goes from 365 to about 740 ms per tick, so ticks fall to about one per second. Use Ollama (own process, unloads when idle) or a larger GPU for live | 30 desk crops with your yes/no answers: accuracy, latency p50 and p95, tick time unchanged while it runs |
| G5d | Example match (built 2026-12-02) | Example sets (`data/examples/<set>/<label>/*.png`, `backend/app/learning/examples.py`; vectors cached per model in `.vectors/`, rebuilt when a picture changes; `vi examples add` from files or a box on a video frame; no UI picker yet), `inference.image_embed` (DINOv2 small / base, pinned; box padded 10 %, padded to a square) → `logic.match_examples` (best label by closest picture, `min_similarity` 0.6, `unknown` keep or drop, only chosen detector names). Desk video, examples = OWLv2 boxes of glasses and phone on 3 frames, 44 other frames: the matched name agrees with the detector's on 133 of 150 boxes (89 %); same-item similarity median 0.78 (glasses) and 0.75 (phone); glasses against phone pictures only: at most 0.48, so 0.6 keeps them apart. Detect + embed + match about 515 ms per frame on the laptop (OWLv2 most of it). `desk-match` file run: 14 my-glasses placements. Not yet the real test: two similar glasses | Two similar glasses models told apart: accuracy on 30 crops |

Counting over time ("how many glasses did the worker make") is a counter on detector or zone events plus a metric, not a VLM question: a VLM sees one picture and small ones count badly. A VLM number answer suits "how many are in this picture" (e.g. on a tray at a checkpoint).

Order: G5a → G5b → G5c → G5d. G5b alone already improves the M1 count (glasses, not hands).

Gotchas:
- A `state_checked` event arrives seconds after its checkpoint. Logic nodes that read it need `late_s`
  (default 2 s, `backend/app/logic/rules.py:192`) above the check timeout, or the result is ignored as late.
- 6 GB laptop GPU: keep the detector loaded, run hands on MediaPipe (CPU) while testing, let Ollama
  load the VLM on demand. Memory per model is unmeasured: G5b and G5c measure it.
- A cloud VLM (Claude, GPT vision through the G6 providers) would send frames off site: off unless a
  deployment turns it on (question 5 below).
- If no candidate reaches the speed needed, later: auto-label frames with the open-vocabulary detector and
  train a small closed-set detector. Its licence must be checked the same way.

### F4. Teach from a prompt
- [x] Built 2026-12-05: `backend/app/learning/draft.py` (numbered-step question per frame, majority smoothing, segments), draft job in `backend/app/learning/jobs.py`, `POST /v1/learning/draft`, Label page **Draft** button (loads unsaved)
- [x] Verify so far: 5 tests with a scripted model; real Qwen3-VL 2B on the toy video: 19 of 19 frames right, 6 s
- [ ] Open: mean boundary error on real demo videos (needs the user's labelled videos); one still frame cannot show motion, so rotate vs flip may need a short clip per question
- [ ] Depends: F3 gate, G5
- [ ] Change: VLM drafts step boundaries on demo videos from the step list; user corrects in the Label page; then `vi teach`
- [ ] Verify: drafted boundaries vs human labels (mean boundary error in seconds), labelling time saved

### G6. Graph from a description (built 2026-12-01)
- [x] Built: `backend/app/assist/` (config + write-only keys bound to their URL, providers, prompt, draft loop), `backend/app/api/assist_routes.py`, `backend/app/cli_assist.py` (`vi assist draft | test | login`), editor `DraftDialog`; providers local OpenAI-compatible (default), Claude API, OpenAI API, Claude subscription (`claude -p`, own login folder), Codex (`codex exec`, tools off); draft opens unsaved under a new name; reason per node in Details; zones to draw and external-effect nodes listed; drafts stored in `data/assist/drafts/`, id in graph `ui.assist`
- [x] Verify so far: 36 tests against fake HTTP servers and fake CLI binaries (no real model); UI walked and measured with a stand-in local server; Codex audit 4 high + 4 medium, re-check 2 high + 6 medium, second re-check 2 medium, all fixed except the Windows Job Object below
- [ ] Open: drafting from a camera frame (needs a vision model; not built); Windows: a CLI child that outlives the CLI itself is not killed (POSIX kills the whole group); the 20-goal benchmark below; real-model tests T7-T10 in `docs/manual-tests.md`
- [ ] Depends: M1 (zone, logic and metric nodes exist to draft with)
- [ ] Files: `backend/app/assist/` (new: prompt builder, draft validator), `backend/app/api/assist_routes.py` (new), editor "Draft from description" panel
- [ ] Change: user writes the goal ("count products put in the tray, alert if a cycle takes over 90 s") and picks a camera frame; the LLM gets the node catalogue (`GET /v1/nodes`: ports, param schemas, descriptions) and returns graph JSON plus metric definitions; the server compiles it (`compile_graph`) and returns errors to the LLM to fix, up to 3 rounds; the draft opens in the editor as unsaved, with the LLM's reasoning per node in each node's Details; zones it cannot place are left for the user to draw. Deploy stays a human action; the LLM never deploys and is not in the running graph
- [ ] Safety: drafts run in preview only; nodes with external effects are flagged for review; prompt and draft are stored with the graph revision for audit
- [ ] Model: Claude via API (cloud role) or a local model on the edge; choice depends on section 7 question 3 and whether goals may leave the site
- [ ] Verify: a fixed set of 20 written goals with hand-built reference graphs: share that compile first time, share that match the reference after review, edits needed per draft, time to a deployed graph vs building by hand

### F8. AWS control plane
- [x] F8a built 2026-12-05: `backend/app/storage/blob.py` (local / S3, safe keys), `backend/app/storage/queue.py` (memory / SQS, visibility timeout, at least once), settings `VI_BLOB_BACKEND`, `VI_QUEUE_BACKEND` and the S3/SQS fields; tested against moto, not real AWS
- [x] F8b built 2026-12-05: `backend/app/control/` (devices: one-time codes, hashed tokens; deployments per station), `backend/app/api/control_routes.py`, `backend/app/edge/sync.py` (pull with SHA-256 check, push from the `event_outbox` table, once-only by event id), `vi devices`, `vi edge`, `--station`; migration 0003. Tested in one process on SQLite (outage, lost replies, bad rows, revocation)
- [x] F8c built 2026-12-05: `VI_TEACH_WORKER=queue` + `vi worker` (`backend/app/learning/jobs.py`: modes local/remote/worker, per-job file locks, fencing by run id, cancel markers, give-back on stop, fail after 3 deliveries); edge downloads taught sets by version (`GET /v1/edge/prototypes/{name}`) and restarts Live on change. Tested on moto in one process
- [ ] Open (F8c): real SQS and EFS run; taught sets in the blob store instead of a shared folder; GPU EC2 setup
- [ ] Open (F8b): UI for devices and stations; user login on the cloud API; Postgres run; cloud registry on disk (needs a persistent volume or a move to the blob store); mTLS
- [ ] Depends: F6
- [ ] Change: S3 and RDS adapters, registry API, SQS teach queue + GPU worker, device enrollment, deployment pull, event push, infrastructure as code
- [ ] Verify: live (teach in AWS, edge pulls the recipe, cut the network for 10 min, events arrive once after reconnect), perf (sync lag and upload volume per hour)

### F9. Generalization
- [ ] Depends: G4, F5, F8
- [ ] Change: procedures B and C, data and config only
- [ ] Verify: code diff between procedure runs is empty, metrics per procedure, both `ROLE=all` and edge + cloud

## 6. Compatibility rules (from day one)

- Graph, recipe and deployment JSON carry `schema_version`. A loader upgrades old versions. Never rewrite stored files in place.
- Nodes are retired as deprecated, never deleted.
- Edge keeps the previous deployment and switches back if the new one fails health checks.
- Cloud API is versioned (`/v1`). An edge on an older version keeps working.

## 7. Open questions

1. Edge PC hardware: GPU model and VRAM. Proposed minimum is 16 GB to run encoder + small VLM together. Guess, confirm in F0.
2. AWS region and account: does the customer need data in a specific region?
3. Answered 2026-12-01: internal first, commercial later. Every model and library must allow commercial use (no AGPL, no non-commercial weights) so nothing is swapped later. Open: RTMW training-data licence (Cocktail14) before a commercial release; MediaPipe is the Apache-2.0 fallback.
4. Answered 2026-12-01: the M1 station is the desk where the eyeglasses are handled (webcam test video). One item = glasses placed in a marked spot: counted when a hand enters that drawn zone (answered 2026-12-01).
5. Answered 2026-12-01: no frames to a cloud VLM by default; a deployment may allow it with a visible flag.
6. Answered 2026-12-01: benchmark labels are yes/no per prompt in a CSV (`frame, prompt, present`), no boxes.
