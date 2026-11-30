# Changelog

Newest first. One line per change a person would notice.

## Unreleased

- `2026-11-30` Fix: rollback picked a wrong revision on Linux (directory listing is unsorted there); it now takes the newest earlier revision.
- `2026-11-30` Web UI at `/` (build with `npm run build` in `frontend/`): node editor (palette from the node catalogue, typed wiring, inspector forms from param schemas, validate, save, deploy, undo/redo), Run page (video + timeline of signals, events and recognised steps), Label page (procedures, step segments, keyboard and frame-step editing), Deployments (history, rollback), Events. Warns before leaving unsaved work.
- `2026-11-30` Few-shot step recognition (F3): model nodes `model.vjepa2` (V-JEPA 2, pinned revision, GPU) and `model.color_motion_baseline` (classical), swappable because both output `embedding`; `inference.match_action` (kNN or prototype, unknown threshold) and `logic.action_events` (unknown never completes a step). New CLI: `vi teach` builds prototypes from labelled demo videos through the graph itself, `vi benchmark` scores labelled test videos (macro F1, edit, F1@k, missing and unknown rates; refuses demo videos), `vi model-bench`. Runs refuse prototypes taught with other window, crop or model settings. Example graph `steps-vjepa2`; example graphs missing from the library are copied in at start.
- `2026-11-30` Backend for the web UI: video library (upload, Range streaming, 4 GB limit via `VI_MAX_UPLOAD_MB`), procedures and step labels with validation, saved graph library (seeded from `configs/graphs`), background runs with a per-tick timeline (`/v1/runs`, preview by default). Serves `frontend/dist` at `/` when built. Optional `ml` extra installs PyTorch (CUDA 12.8) and transformers.
- `2026-11-30` Storage and API: events in SQLite or Postgres via Alembic migrations (idempotent on event_id), versioned deployments with rollback, `/v1` API, `vi` CLI (nodes, validate, run, deploy, rollback, history), demo motion graph. API now starts with `uvicorn app.main:create_app --factory`.
- `2026-11-30` Runtime: rolling frame buffer, video file source, offline replay runner (source clock) and live runner (acquisition never waits on inference; overrun ticks are dropped). Nodes: camera window, crop region, motion, event on change, store events.
- `2026-11-30` Platform core: node registry with typed ports and Pydantic params, graph JSON validation and compilation, tick engine with preview/deployed modes and node state.
- `2026-11-30` Repo created: uv project on Python 3.11, FastAPI app with `GET /health`, CI, Docker files.
