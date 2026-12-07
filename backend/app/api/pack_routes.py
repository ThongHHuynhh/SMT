"""HTTP API v1: monitor packs, ready groups of nodes and alert rules added to a graph."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.platform.graph import GraphSpec
from app.platform.packs import Pack, PackError, add_pack

pack_router = APIRouter(prefix="/v1/packs")


class AddPack(BaseModel):
    graph: GraphSpec
    name: str = Field(min_length=1, max_length=24)


def _packs(request: Request) -> dict[str, Pack]:
    packs: dict[str, Pack] = request.app.state.packs
    return packs


@pack_router.get("")
def list_packs(request: Request) -> list[dict[str, Any]]:
    return [pack.summary() for pack in _packs(request).values()]


@pack_router.post("/{pack_id}/add")
def add(request: Request, pack_id: str, body: AddPack) -> dict[str, Any]:
    """The graph with the pack added under ``name`` (nothing is saved), and which nodes
    were added, reused and changed."""
    pack = _packs(request).get(pack_id)
    if pack is None:
        raise HTTPException(404, f"no pack {pack_id!r}")
    try:
        graph, report = add_pack(body.graph, pack, body.name)
    except PackError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"graph": graph.model_dump(mode="json"), **report}
