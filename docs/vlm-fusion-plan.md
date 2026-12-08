# VLM observations, state confirmation and two-camera fusion plan (V slices)

Goal (user, 2026-12-08): a monitor that watches a region or object, asks Qwen3-VL 2B a
focused question, confirms the answer over time, cross-checks two cameras, and produces
traceable events, inspections, procedure outcomes and metrics. Built in SMT, in place.

First use case: two cameras, one station, one work item. Is its lid closed? Track the
confirmed state, emit **one** closing event on a supported open → closed change, and give a
pass / fail / unknown / missed inspection when the item leaves.

Status: user go 2026-12-08. Decisions: one webcam now, the second camera is optional
(everything must work with one camera; fusion is an extra step); build P0-P5 straight,
report after each phase, stop before P6; one Codex audit of the whole work at the end (no
per-phase audit). P0-P5 done; P6 needs the second camera and labelled clips.

```
evidence ─► prediction ─► validated observation ─► entity (association) ─► fusion
   ─► temporal state ─► transition events ─► inspections / procedures ─► event manager ─► metrics
```

## 1. What exists (read in code, 2026-12-08)

| Area | Today | Gap for this plan |
|---|---|---|
| VLM check | `select.event_crops` → `inference.ask_image` (async) → `logic.answer_events` ([ask.py](../backend/app/nodes/ask.py)) | One answer = one event. No validity vs value split, no entity, no confirmation over time, no provenance of prompt/schema |
| Port types | Fixed enum, 13 types ([types.py:16](../backend/app/platform/types.py#L16)) | No evidence / prediction / observation / state types |
| Async outputs | Only `events`, `answers`; engine concatenates lists ([registry.py:47](../backend/app/platform/registry.py#L47), [engine.py:243](../backend/app/platform/engine.py#L243)) | New batch types need registry + merge support |
| Cameras | `Services.frames` is already a dict per camera ([context.py](../backend/app/platform/context.py)); but `LiveManager`, `LiveRunner`, replay take one source + one buffer ([live.py](../backend/app/runtime/live.py), [runner.py](../backend/app/runtime/runner.py), [graph_inputs.py:12](../backend/app/runtime/graph_inputs.py#L12) refuses 2 cameras) | Multi-source runtime, station clock, offsets |
| Procedure | `CycleManager` keeps one open cycle per camera ([process.py:58](../backend/app/logic/process.py#L58)) | Configurable correlation key |
| Event manager | One per graph, gets every event, policy → alert ([manager.py](../backend/app/nodes/manager.py)) | Reused as is |
| Storage | `events`, `alerts`, devices/outbox; migrations 0001–0004 | No observations, transitions, inspections |
| Metrics | filter + measure (count, distinct_tracks, sum, mean, p50, p95, max, share_of_time) ([compute.py](../backend/app/metrics/compute.py)) | Coverage / rate measures, unknown time excluded, revision-aware inspections |

## 2. Data contracts (P0)

All in a new module `backend/app/platform/observations.py`. Each batch has
`schema_version: 1` and `items`; every record is frozen. The application fills identity,
time and provenance; the VLM only gives the answer text.

| Record | Key fields |
|---|---|
| `Provenance` | graph_hash, deployment_revision, pack id@version (from node `ui`), node_id, model_id (with revision), prompt_version (hash of question + format), answer_schema id@version, policy_version (hash of node params) |
| `FrameRef` | camera_id, source_session, ts (source clock), region actually cut (after clipping), seq |
| `EvidenceItem` | evidence_id (hash of camera + session + frame ts + regions), request_id, monitor_id, station_id, entity_id (local), cycle_id?, trigger_event_id?, frames: tuple[FrameRef], t_start, t_end, clock (`station` / `source`), timing_uncertainty_s, images (in memory only, never stored) |
| `Prediction` | request_id, evidence_id, predicate, raw_text (≤500 chars), model_id, prompt_version, completed_mono (inference end), latency_s, attempt, error? |
| `Observation` | observation_id, request_id, monitor_id, station_id, entity_id, cycle_id?, camera_id, source_session, predicate, value (bool / number / choice / None), value_type, validity (`valid`, `invalid`, `unobservable`, `failed`), reason, interval (t_start, t_end), completed_ts, clock, uncertainty_s, evidence_ids, frames, provenance |
| `StateUpdate` | monitor_id, entity_id, predicate, state (value or `unknown`), candidate + progress (k of n, held seconds), effective_ts, confirmed_ts, last_supported_ts, expires_ts, transition (`none`, `established`, `changed`, `expired`, `cleared`, `reset`), supporting / contradicting observation ids, policy_version |
| `FusedObservation` | an `Observation` with camera_id `@fused` (reserved, not a camera), plus `sources`: supporting, contradicting, stale, missing (each camera + observation ids) and outcome (`agree`, `conflict`, `insufficient`) |

Port types added (names are graph contract, never renamed): `evidence`, `predictions`,
`observations`, `states`. Async outputs may now be `predictions`. Batches merge through one
`merge(batches)` per batch type; the registry accepts an async output type only if it is a
list type or has a merge, and the engine uses that merge (lists keep today's concatenation).

New event categories: `state_established`, `state_changed`, `state_unknown`,
`fusion_conflict`, `insufficient_evidence`, `inspection_started`, `inspection_resolved`.
New verification value: `missed`. Old categories and values keep their meaning.

## 3. Nodes

| Node | One line | Key settings |
|---|---|---|
| `select.evidence_window` | Frames of a region or tracked object, on an event or every N s, with full frame refs | trigger filter or `every_s`, frames, span_s, region / follow track, entity_from (`fixed`, `track`, `zone`), monitor_id, max waiting |
| `inference.observe` | Async VLM block: one focused question per evidence item; Model setting reuses the `ask_image` catalogue | model, predicate, question, answer_type (`yes_no`, `choice`, `number`), choices, timeout_s, `replace_stale_s` |
| `logic.validate_observations` | Strict parse: valid / invalid / unobservable / failed; truncated or extra words stay invalid, never false | answer_type, choices, unobservable words, strict |
| `logic.associate_entity` | Fixed table (camera, zone or track subject) → canonical entity; no re-identification | mappings, unmapped: drop / keep local |
| `logic.merge_observations` | Up to 4 observation streams into one, once per observation id | — |
| `logic.fuse_evidence` | Align by observation time, wait bounded, apply policy, keep every source's role | policy (`all_required_agree`, `any_valid_positive`, `preferred_source`), required cameras, preferred camera, align_s, max_wait_s, stale_s, negative coverage, recheck budget |
| `logic.stabilize_state` | N-of-M, hold time, max gap, clear rule, expiry, per monitor + entity + predicate | n, m, min_hold_s, max_gap_s, clear (n, m), expire_s, view on Live |
| `logic.state_events` | State updates → `state_changed` (from, to) / `state_established` / `state_unknown`; only supported changes are actions | which transitions emit, action name |
| `logic.correlate_events` | `dedupe`: one station event per entity occurrence; `join`: trigger opens an inspection, state or answer resolves it by deadline | mode, key (`entity`, `track`, `zone`, `cycle`), window_s, deadline_s, pass condition |

Rules that hold in every node:
- Unknown is never false. An invalid answer, a timeout and "cannot see" are separate validities.
- Confirmation counts **distinct evidence ids**: two analyses of one frame count once; two
  cameras count as two only when their frames differ by camera and session.
- Initial establishment (first confirmed state after start, reconnect or redeploy) is
  `state_established`, never an action.
- Time is observation time (`interval`), never answer arrival time.
- Every queue, history, window and buffer has a fixed cap and logs what it drops.
- Fused records keep their sources; a fused event never claims one camera.

Compatibility adapter: `logic.answers_to_observations` turns today's `answers` into
observations, so old graphs can feed the new state nodes. `ask_image`, `answer_events` and
saved graphs are untouched.

## 4. Fusion details (P2)

| Topic | Rule |
|---|---|
| Entity | Explicit station / entity mapping only. Unmapped observations are dropped (or kept local) and counted |
| Alignment | Two observations align when their intervals overlap within `align_s` (default 1.0 s) on the station clock |
| Waiting | A group waits for required sources at most `max_wait_s` (default 3 s) after its newest interval end, then decides with what it has |
| Late | An observation whose interval overlaps a decided group (widened by half of `align_s`), or about frames older than `stale_s`, is `stale`: kept in the next fused record's sources, never changes a decided result |
| Not values | `conflict` fused records are `invalid`, `insufficient` ones `unobservable`: Confirm state never counts them |
| `all_required_agree` | Every required camera valid and same value → agree; differing values → `conflict`; any missing / invalid → `insufficient` |
| `any_valid_positive` | Any valid positive → positive. Negative only with **negative coverage**: every required camera valid-negative in the window |
| `preferred_source` | Preferred camera's valid value wins; others become supporting or contradicting; preferred missing → next in order |
| Recheck | On conflict / insufficient, at most `recheck_max` (default 0) extra waits of `recheck_s` (default 2 s) for newer answers of the same cameras (no request loop: graphs stay acyclic); decided early once definite, else the outcome stands |
| Bounds | ≤ 64 open groups per node, ≤ 8 observations per group; overflow drops oldest groups as `insufficient` |

## 5. Multi-camera runtime (P3)

| Topic | Rule |
|---|---|
| Config | `LiveConfig.cameras: [{id, source, max_side, offset_s}]`. Empty list = today's single `source` path, unchanged |
| Sources | One acquisition thread, buffer, reconnect loop and `source_session` (run id + connect count) per camera |
| Clock | Live: epoch on every camera, tick on the station wall clock. Recorded: file time + explicit `offset_s` per video |
| Failure | A dead camera emits `camera_disconnected` and its evidence stops; other cameras keep ticking; fusion sees it as `missing` |
| Inference | One shared VLM worker per engine (today's async worker); warm-up at start; readiness on the status; `replace_stale_s` drops waiting work older than that |
| Required work | An inspection whose evidence never ran resolves as `missed` at its deadline |
| Status | Per camera: health, fps, last frame age, session. Per async node: queue length, oldest age, latency p50/p95, rejected, replaced. Coverage per monitor |
| Replay | `vi run-station --video cam0=<id> --video cam1=<id>@<offset_s> --graph <name>` and `vi replay-observations <file.jsonl>` (deterministic logic replay) |

## 6. Correlation, procedures, storage, metrics (P4)

| Topic | Rule |
|---|---|
| Dedupe | Same canonical entity + same event kind with event times within `window_s` → one station event listing every source event |
| Join / inspection | The trigger creates `inspection_id` (stored with the trigger) and carries it through evidence, prediction and observation; resolves `passed` / `failed` / `unknown` by deadline, else `missed` |
| Late results | A result whose inspection is closed or whose cycle id differs is recorded as late and changes nothing |
| Corrections | A person's correction is a new inspection revision (who, why, when); writes are idempotent on (inspection_id, revision) |
| Procedure | `logic.process` gets `cycle_key`: `camera` (default, today), `entity`, `track`, `zone`, `subject`. Unverified steps are `insufficient_evidence`, not missing. Restart: open cycles become `process_interrupted`, states start unknown, no confirmation restored |
| Tables | Migration 0005: `observations`, `state_transitions`, `inspections`, `inspection_revisions` (all new; events and alerts untouched) |
| Retention | `VI_KEEP_OBSERVATIONS_DAYS` (default 30), `VI_KEEP_RESULTS_DAYS` for transitions and inspections (default 365); `vi db-prune` and a daily prune in the server |
| Metrics | New measures `rate` (share of matching events with a second filter) and `state_time` (confirmed time per state from transitions, unknown excluded); inspections counted by latest revision; aggregation reads ids once |
| Metrics shipped as examples | unique closings per hour, inspection coverage, failure rate, unknown + missed share, conflicts per hour, confirmation delay p50/p95 |

## 7. Editor, review, packs (P5)

- Schema-driven controls for answer type, confirmation (n of m, hold, gap, expiry), camera
  mapping table, alignment and fusion policy, deadlines, correlation key.
- Live panel per state monitor: current state, candidate with progress, last evidence and
  why it was accepted or rejected (validity + reason).
- Results → Inspections: list, filter by outcome, open the evidence frames of each camera,
  correct with a reason (new revision).
- Packs (each keeps `pack` id@version in node `ui`): `condition-single-camera`,
  `cross-check-two-cameras`, `exit-inspection`, `three-step-procedure`. Upstream window /
  model nodes are shared only when their settings are compatible (existing `share_when`).
- Example graph `lid-two-cameras`.

## 8. Phases and acceptance tests

Each phase: tests, `scripts/check.sh`, frontend checks where touched, CHANGELOG line,
HANDOFF update, local commit. Synthetic observation fixtures test logic only; they never
count as model accuracy.

| ID | Build | Acceptance tests |
|---|---|---|
| P0 | Contracts, 4 port types, batch merge in registry + engine, frontend port colours, JSONL observation fixtures + `vi replay-observations` | Old graphs compile with same hash; async node with `predictions` output merges across ticks; fixture replay gives identical output twice; old release reads new event categories (or the gap is documented) |
| P1 | `evidence_window`, `observe`, `validate_observations`, `stabilize_state`, `state_events`, `answers_to_observations`; single-camera lid graph | Invalid / truncated answer stays invalid; duplicate evidence cannot confirm; expiry and reconnect give `state_unknown`; startup closed gives `state_established`, no closing event; one open → closed gives exactly one `state_changed`; preview sends no external effect |
| P2 | `associate_entity`, `merge_observations`, `fuse_evidence` on recorded observation streams | Agreement, conflict, occlusion (unobservable), staleness, clock skew within / outside `align_s`; same frame analysed twice counts once; delayed and out-of-order results; wait and recheck budgets end |
| P3 | Multi-camera live + replay runtime, scheduling, status | Camera B dies, camera A keeps ticking and fusion reports `missing`; reconnect starts a new session and drops old evidence; redeploy cannot reuse stale evidence; queue stays bounded under a burst; single-camera config and API unchanged |
| P4 | `correlate_events`, `cycle_key`, migration 0005, stores, retention, metric measures | Two detections of one occurrence count once; two nearby occurrences stay two; late inspection result cannot touch another entity or cycle; every required inspection resolves; retry writes and re-aggregation give the same totals; migration up / down / up |
| P5 | Editor controls, Live state panel, Inspections review, 4 packs, example graph | Browser walk with measured layout; pack insert compiles; correction creates a revision and metrics follow it |
| P6 | Regression, real-video evaluation, performance and soak | Full suite; real Qwen3-VL 2B on labelled two-camera clips (accuracy, confirmation delay, unknown share); tick and queue numbers on the 6 GB laptop; 60-min soak with flat memory |

## 9. Compatibility decisions

- Every new setting defaults to today's behaviour; no existing node changes meaning.
- New port types and event categories only add. A graph using new nodes does not load in an
  older release (unknown node type): deploy a pre-V graph before rolling back.
- `LiveConfig` keeps `source`; `cameras` is optional. `LiveConfig` does not forbid extra
  keys today, so an older release ignores `cameras` and runs the single `source` (checked
  again in P3).
- Migration 0005 only adds tables. Rollback: `vi db-downgrade 0004 --yes` drops them
  (their data is lost; events and alerts stay).
- `logic.process` default `cycle_key: camera` keeps today's cycles.

## 10. Deferred (not in this plan)

Automatic cross-camera re-identification; camera calibration / homography; more than two
cameras tested (code allows N, tests use 2); PTZ; fusion in the cloud; training or
fine-tuning; VLM self-reported confidence (never asked, never used); per-person identity;
real AWS; pushing to the remote.

## 11. Risks

| Risk | Plan |
|---|---|
| 6 GB GPU: detector + in-process Qwen used ~5.8 GB with one camera | Two cameras share one VLM worker; measure in P3; Ollama / server model as the fallback |
| VLM answer rate below what confirmation needs (0.3–2.3 s per answer) | N-of-M and hold defaults sized from measured rate in P1; status shows coverage |
| No two-camera labelled recordings yet | P0–P5 run on fixtures and existing videos; P6 needs the user's clips |
