# Changelog

Newest first. One line per change a person would notice.

## Unreleased

- `2026-11-30` Runtime: rolling frame buffer, video file source, offline replay runner (source clock) and live runner (acquisition never waits on inference; overrun ticks are dropped). Nodes: camera window, crop region, motion, event on change, store events.
- `2026-11-30` Platform core: node registry with typed ports and Pydantic params, graph JSON validation and compilation, tick engine with preview/deployed modes and node state.
- `2026-11-30` Repo created: uv project on Python 3.11, FastAPI app with `GET /health`, CI, Docker files.
