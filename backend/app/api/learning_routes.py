"""HTTP API v1: taught prototype sets, background teach, benchmark and draft-label jobs."""

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from app.learning.jobs import (
    BenchmarkRequest,
    DraftRequest,
    Job,
    JobError,
    JobNotFound,
    LearningJobs,
    TeachRequest,
)
from app.learning.prototypes import list_prototype_sets
from app.platform.graph import GraphError

router = APIRouter(prefix="/v1")


def _jobs(request: Request) -> LearningJobs:
    jobs: LearningJobs = request.app.state.learning
    return jobs


@router.get("/prototypes")
def list_prototypes(request: Request) -> list[dict[str, Any]]:
    """Taught sets: name, procedure, model, references per step and source videos."""
    return list_prototype_sets(_jobs(request).library.prototypes_dir)


def _submit(fn: Any, body: Any) -> Job:
    try:
        job: Job = fn(body)
    except GraphError as exc:
        raise HTTPException(422, detail={"issues": [i.to_dict() for i in exc.issues]}) from exc
    except JobError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return job


@router.post("/learning/teach", status_code=202)
def start_teach(request: Request, body: TeachRequest) -> Job:
    """Queue teaching a prototype set from the procedure's demo videos through a saved graph."""
    return _submit(_jobs(request).submit_teach, body)


@router.post("/learning/benchmark", status_code=202)
def start_benchmark(request: Request, body: BenchmarkRequest) -> Job:
    """Queue scoring a saved graph's step matching on the procedure's test videos."""
    return _submit(_jobs(request).submit_benchmark, body)


@router.post("/learning/draft", status_code=202)
def start_draft(request: Request, body: DraftRequest) -> Job:
    """Queue drafting step labels for one video with a vision model (never saved by itself)."""
    return _submit(_jobs(request).submit_draft, body)


@router.get("/learning/jobs")
def list_jobs(request: Request) -> list[Job]:
    return _jobs(request).list()


@router.get("/learning/jobs/{job_id}")
def get_job(request: Request, job_id: str) -> Job:
    try:
        return _jobs(request).get(job_id)
    except JobNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc


@router.post("/learning/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> Job:
    try:
        return _jobs(request).cancel(job_id)
    except JobNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
