"""HTTP API v1 for the graph drafting assistant (G6). Drafts are returned for review;
nothing here saves a graph or deploys one."""

import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.assist.config import AssistStore, ConfigError, ConfigPatch, ProviderName
from app.assist.draft import MAX_GOAL_CHARS, Drafter
from app.assist.providers import Message, Provider, ProviderError, make_provider

router = APIRouter(prefix="/v1/assist")
TEST_PROMPT = 'Reply with exactly this JSON and nothing else: {"ok": true}'


class ProviderChoice(BaseModel):
    provider: ProviderName | None = None


class DraftRequest(ProviderChoice):
    goal: str = Field(min_length=1, max_length=MAX_GOAL_CHARS)


def _store(request: Request) -> AssistStore:
    store: AssistStore = request.app.state.assist
    return store


def _provider(request: Request, name: ProviderName | None) -> Provider:
    overrides: dict[str, Any] = getattr(request.app.state, "assist_overrides", {}) or {}
    try:
        return make_provider(_store(request), name, commands=overrides.get("commands"),
                             urls=overrides.get("urls"))
    except ConfigError as exc:
        raise HTTPException(500, detail=str(exc)) from exc


@router.get("/config")
def get_config(request: Request) -> dict[str, Any]:
    try:
        return _store(request).public()
    except ConfigError as exc:
        raise HTTPException(500, detail=str(exc)) from exc


@router.put("/config")
def put_config(request: Request, patch: ConfigPatch) -> dict[str, Any]:
    store = _store(request)
    try:
        store.update(patch)
        return store.public()
    except ConfigError as exc:
        raise HTTPException(422, detail=str(exc)) from exc


@router.post("/test")
def test(request: Request, body: ProviderChoice) -> dict[str, Any]:
    """One tiny call to check the provider answers. Uses the account's quota."""
    provider = _provider(request, body.provider)
    started = time.monotonic()
    try:
        completion = provider.complete("Reply with JSON only.", [Message("user", TEST_PROMPT)])
    except ProviderError as exc:
        return {"ok": False, "provider": provider.name, "error": str(exc),
                "elapsed_s": round(time.monotonic() - started, 2)}
    return {"ok": True, "provider": provider.name, "model": completion.model,
            "reply": completion.text[:200], "elapsed_s": round(completion.elapsed_s, 2)}


@router.post("/draft")
def draft(request: Request, body: DraftRequest) -> dict[str, Any]:
    drafter: Drafter = request.app.state.drafter
    provider = _provider(request, body.provider)
    try:
        return drafter.draft(body.goal, provider).to_dict()
    except ProviderError as exc:
        raise HTTPException(502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc


@router.get("/drafts/{draft_id}")
def stored_draft(request: Request, draft_id: str) -> dict[str, Any]:
    drafter: Drafter = request.app.state.drafter
    try:
        return drafter.load(draft_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(404, detail=f"draft {draft_id!r} not found") from exc
