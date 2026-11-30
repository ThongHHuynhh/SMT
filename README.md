# Visual Intelligence

Teach a manufacturing procedure from a few demo videos, then monitor it live.
New procedures change data only: a node graph, a recipe and demo videos.

Plans: [docs/build-plan.md](docs/build-plan.md) (audit and phases) and
[docs/platform-plan.md](docs/platform-plan.md) (platform design, edge + AWS).

## Status

| Phase | State |
|---|---|
| F0 repo and environment | done |
| F1 platform core, no models | in progress |
| F2 to F9 | not started |

No AI model runs yet. Nothing in this repo fakes model output.

## Setup

Needs [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 itself.

```bash
uv sync
uv run pytest
uv run uvicorn app.main:app --app-dir backend --port 8000
```

Open `http://localhost:8000/health`.

## Settings

Environment variables, or a `.env` file in the working folder.

| Variable | Default | Meaning |
|---|---|---|
| `VI_ROLE` | `all` | `edge`, `cloud` or `all` |
| `VI_DATA_DIR` | `data` | Runtime data: database, deployments |
| `VI_DATABASE_URL` | SQLite in `VI_DATA_DIR` | SQLAlchemy URL |
| `VI_STATION_ID` | `station-1` | Station name written on every event |

## Docker

```bash
docker compose -f docker/compose.yaml up --build
```
