# Visual intelligence platform plan

Goal: one platform where a new procedure is taught and monitored by changing data only (graph JSON, recipe, demo videos), never code.
It runs as a local edge PC next to the camera plus an AWS control plane.
This plan wraps the phases in [build-plan.md](build-plan.md). Its recognition gate (P2) still decides whether the product works at all.

Decisions taken (2026-11-30): hybrid edge + cloud, copy EyeQ's pattern into a new repo, visual node editor.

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
| `embedding` | encoder_id, vector or sequence, clip time range | Encoder node |
| `action_scores` | time, ranked (step_id, score), raw label, unknown flag | Matcher node |
| `detections` / `tracks` | bbox, label, score, track_id | Detector and tracker nodes |
| `process_state` | cycle_id, current step, expected next, completed, missing | Process engine node |
| `events` | the event schema from spec section 14 | Engine, counter, rule and VLM nodes |
| `count` | counter id, totals by status (conforming, nonconforming, uncertain) | Counter node |
| `trigger`, `boolean`, `records`, `image`, `any` | Same as EyeQ | Various |

Assets, all versioned and immutable once published:

| Asset | Content | Stored as |
|---|---|---|
| Pipeline template | Graph JSON (nodes, params, wires) | JSON |
| Recipe | Steps, transitions, conditions, thresholds (spec section 9) | JSON validated by Pydantic |
| Prototype set | Embeddings per step, encoder_id, source clips | `.safetensors` + JSON index |
| Model | Checkpoint id, version, license, precision | Model registry entry |
| Deployment | Station id, template revision, recipe version, model versions, hash | JSON with revisions |

## 3. Engine design

| Task | Current state / problem | Recommended state / solution | Next step |
|---|---|---|---|
| Time | EyeQ runs the whole graph per frame. Video actions need 2 s windows at 0.5 s stride. | Camera thread fills a ring buffer and never waits. A scheduler ticks the graph every stride (default 0.5 s). The window node reads the last N seconds from the buffer. | Build in F1. |
| Node rate | All nodes run each pass. | Node spec gets `rate`: `tick` (default), `frame` (counter, motion) or `async`. | Build in F1. |
| State | EyeQ marks state with decorators. Process engine and counter hold long-lived state. | Node spec gets `state=True`. The engine owns a state object per node, resets it on redeploy, and snapshots it for crash recovery. | Build in F1. |
| Slow nodes | A VLM call takes seconds and must not stall the tick. | `async` nodes submit to a worker pool and emit their result as an event on a later tick. | Build in F6. |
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

## 5. Slices in landing order

```
F0 ──► F1 ──► F3 (gate) ──► F4 ──┐
F2 (data) ──────┘           F5 ──┴─► F6 ──► F7 (editor) ──► F9
                                       └──► F8 (cloud) ──────┘
```

F1 and F2 run in parallel. F7 and F8 run in parallel. Nothing after F3 starts until F3 passes.

### F0. Repo and environment
- [ ] Depends: answer to hardware question in build-plan.md
- [ ] Files: `pyproject.toml`, `docker/`, `configs/`, `README.md`
- [ ] Change: uv project, Python 3.11, PyTorch for CUDA 12.8+, CI running lint and tests, `ROLE` setting
- [ ] Result: `docker compose up` starts an empty API with `/health`
- [ ] Verify: unit (CI green), live (`/health` returns ok in the container), perf (model smoke script prints VRAM and clip latency, 5 runs, median and spread)

### F1. Platform core (no models)
- [ ] Depends: F0
- [ ] Files: `backend/app/platform/` (types, registry, graph, engine, scheduler, deployments, storage interfaces)
- [ ] Change: data shapes from section 2, node registry with `rate` and `state`, graph validation, tick engine, ring buffer, deployment revisions with hash and rollback
- [ ] Nodes: video file input, ROI crop, window, frame-difference motion, event sink. All real code, no fake inference.
- [ ] Result: a graph JSON plays a video file and writes motion events to SQLite
- [ ] Verify: unit (bad wiring, cycles and unknown node types rejected, rollback restores the old graph), live (run the graph on a recorded video), perf (camera thread drops no frames while a slow node runs, ticks stay within 10% of stride)

### F2. Data (parallel with F1)
- [ ] Depends: F0
- [ ] Change: record and label procedure A per build-plan.md P1
- [ ] Verify: label validator script passes

### F3. Recognition nodes and gate
- [ ] Depends: F1, F2
- [ ] Files: `backend/app/nodes/encoder.py`, `matcher.py`, `benchmarks/`
- [ ] Change: encoder node (V-JEPA 2 and one image encoder), matcher node (kNN, prototype, unknown threshold), benchmark CLI that runs a graph over labelled videos
- [ ] Verify: frame macro F1 and edit score on held-out videos, runs and spread recorded. Gate per build-plan.md P2.

### F4. Teach job
- [ ] Depends: F3
- [ ] Change: VLM node, DTW alignment, prototype builder, recipe draft writer, job runner
- [ ] Verify: auto boundaries vs labels, recipe passes validation, teach time recorded

### F5. Process engine, counter, events
- [ ] Depends: F3
- [ ] Change: pure process graph executor, cycle manager, counter, event writer, each wrapped as a node. CLI experiment from spec section 23.
- [ ] Verify: unit (spec section 18 list), live (CLI on procedure A test videos), metrics reported

### F6. Edge runtime
- [ ] Depends: F4, F5
- [ ] Change: live camera node with reconnect, async VLM node, local API + WebSocket, outbox table, live monitor page
- [ ] Verify: live (file-as-camera matches F5 metrics, unplug and replug recovers), perf (8 h soak with flat memory, latency from action end to event)

### F7. Visual node editor
- [ ] Depends: F6
- [ ] Files: `frontend/` (React, TypeScript, React Flow)
- [ ] Change: palette from `GET /nodes`, wiring with type check, inspector from param specs, preview run, deploy with revision history
- [ ] Verify: live (build the procedure A graph from an empty canvas, deploy, see events), UI measured per CLAUDE.md layout rules. Review-gated: operator checks before merge.

### F8. AWS control plane (parallel with F7)
- [ ] Depends: F6
- [ ] Change: S3 and RDS adapters, registry API, SQS teach queue + GPU worker, device enrollment, deployment pull, event push, infrastructure as code
- [ ] Verify: live (teach in AWS, edge pulls the recipe, cut the network for 10 min, events arrive once after reconnect), perf (sync lag and upload volume per hour)

### F9. Generalization
- [ ] Depends: F7, F8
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
3. Commercial product or internal tool (licenses, from build-plan.md)?
