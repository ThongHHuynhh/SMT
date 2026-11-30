# Changelog

Newest first. One line per change a person would notice.

## Unreleased

- `2026-11-30` Backend for the web UI: video library (upload, Range streaming, 4 GB limit via `VI_MAX_UPLOAD_MB`), procedures and step labels with validation, saved graph library (seeded from `configs/graphs`), background runs with a per-tick timeline (`/v1/runs`, preview by default). Serves `frontend/dist` at `/` when built. Optional `ml` extra installs PyTorch (CUDA 12.8) and transformers.
- `2026-11-30` Storage and API: events in SQLite or Postgres via Alembic migrations (idempotent on event_id), versioned deployments with rollback, `/v1` API, `vi` CLI (nodes, validate, run, deploy, rollback, history), demo motion graph. API now starts with `uvicorn app.main:create_app --factory`.
- `2026-11-30` Runtime: rolling frame buffer, video file source, offline replay runner (source clock) and live runner (acquisition never waits on inference; overrun ticks are dropped). Nodes: camera window, crop region, motion, event on change, store events.
- `2026-11-30` Platform core: node registry with typed ports and Pydantic params, graph JSON validation and compilation, tick engine with preview/deployed modes and node state.
- `2026-11-30` Repo created: uv project on Python 3.11, FastAPI app with `GET /health`, CI, Docker files.
