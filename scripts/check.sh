#!/usr/bin/env bash
# Run every pre-commit check; stops at the first failure.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run ruff check
uv run mypy
uv run pytest -q
