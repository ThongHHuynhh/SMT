# Visual Intelligence

If `HANDOFF.md` exists at the repo root, read it first. It holds work in progress.

- Plans: `docs/build-plan.md`, `docs/platform-plan.md`.
- Every change a person would notice gets one line in `CHANGELOG.md`.
- Never fake model output. A missing model is an error, not a mock.
- Run `scripts/check.sh` before each commit (ruff, mypy, pytest; stops on the first failure).
