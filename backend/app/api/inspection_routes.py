"""HTTP API v1: inspections (list, one with its revisions and observations, correct)."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from app.storage.records import InspectionNotFound, RecordStore, RevisionConflict

inspection_router = APIRouter(prefix="/v1/inspections")

Status = Literal["open", "passed", "failed", "unknown", "missed"]


def _records(request: Request) -> RecordStore:
    store: RecordStore = request.app.state.records
    return store


@inspection_router.get("")
def list_inspections(request: Request, status: Status | None = None,
                     station_id: str | None = None,
                     limit: Annotated[int, Query(ge=1, le=1000)] = 100) -> dict[str, Any]:
    """Newest first; ``status`` is the current one (after corrections)."""
    return {"inspections": _records(request).inspections(station_id=station_id, status=status,
                                                         limit=limit)}


@inspection_router.get("/{inspection_id}")
def get_inspection(request: Request, inspection_id: str) -> dict[str, Any]:
    """One inspection with its correction revisions and the observations behind it."""
    try:
        return _records(request).get(inspection_id)
    except InspectionNotFound as exc:
        raise HTTPException(404, detail="no such inspection") from exc


class Correction(BaseModel):
    status: Literal["passed", "failed", "unknown", "missed"]
    reason: str = Field(min_length=1, max_length=500)
    reviewer: str = Field(min_length=1, max_length=128)
    base_revision: int = Field(ge=0, description="The revision this correction was made on.")


@inspection_router.post("/{inspection_id}/revisions")
def correct_inspection(request: Request, inspection_id: str,
                       correction: Correction) -> dict[str, Any]:
    """A person's correction, stored as the next revision. 409 when someone corrected it
    since ``base_revision``; repeating the same correction returns it unchanged."""
    try:
        return _records(request).correct(inspection_id, status=correction.status,
                                         reason=correction.reason,
                                         reviewer=correction.reviewer,
                                         base_revision=correction.base_revision)
    except InspectionNotFound as exc:
        raise HTTPException(404, detail="no such inspection") from exc
    except RevisionConflict as exc:
        raise HTTPException(409, detail=str(exc)) from exc
