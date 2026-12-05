"""HTTP API v1: videos, procedures, labels, saved graphs, background runs."""

from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse

from app.library.annotations import (
    LabelError,
    Labels,
    LabelsIn,
    LabelStore,
    NotFound,
    Procedure,
    ProcedureStore,
)
from app.library.graphs import GraphLibrary, GraphNotFound
from app.library.videos import Video, VideoError, VideoLibrary, VideoNotFound, VideoTooLarge
from app.platform.graph import GraphError, GraphSpec
from app.runtime.jobs import RunError, RunManager, RunNotFound, RunRequest

router = APIRouter(prefix="/v1")

MEDIA_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
               ".webm": "video/webm", ".mkv": "video/x-matroska", ".avi": "video/x-msvideo"}


def _state(request: Request, name: str) -> Any:
    return getattr(request.app.state, name)


def _videos(request: Request) -> VideoLibrary:
    library: VideoLibrary = _state(request, "videos")
    return library


def _procedures(request: Request) -> ProcedureStore:
    store: ProcedureStore = _state(request, "procedures")
    return store


def _labels(request: Request) -> LabelStore:
    store: LabelStore = _state(request, "labels")
    return store


def _graphs(request: Request) -> GraphLibrary:
    library: GraphLibrary = _state(request, "graphs")
    return library


def _runs(request: Request) -> RunManager:
    manager: RunManager = _state(request, "runs")
    return manager


# Videos ---------------------------------------------------------------------

@router.get("/videos")
def list_videos(request: Request) -> list[Video]:
    return _videos(request).list()


@router.post("/videos", status_code=201)
def upload_video(request: Request, file: Annotated[UploadFile, File()]) -> Video:
    try:
        return _videos(request).add(file.file, file.filename or "upload")
    except VideoTooLarge as exc:
        raise HTTPException(413, detail=str(exc)) from exc
    except VideoError as exc:
        raise HTTPException(422, detail=str(exc)) from exc


@router.get("/videos/{video_id}/file")
def video_file(request: Request, video_id: str) -> FileResponse:
    try:
        path = _videos(request).path(video_id)
    except VideoNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix.lower(),
                                                         "application/octet-stream"))


@router.delete("/videos/{video_id}", status_code=204)
def delete_video(request: Request, video_id: str) -> Response:
    try:
        _videos(request).delete(video_id)
    except VideoNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    _labels(request).delete(video_id)
    return Response(status_code=204)


# Procedures and labels ------------------------------------------------------

@router.get("/procedures")
def list_procedures(request: Request) -> list[Procedure]:
    return _procedures(request).list()


@router.put("/procedures/{procedure_id}")
def put_procedure(request: Request, procedure_id: str, procedure: Procedure) -> Procedure:
    if procedure.id != procedure_id:
        raise HTTPException(422, detail="procedure id in the body must match the URL")
    return _procedures(request).put(procedure)


@router.delete("/procedures/{procedure_id}", status_code=204)
def delete_procedure(request: Request, procedure_id: str) -> Response:
    try:
        _procedures(request).delete(procedure_id)
    except NotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    return Response(status_code=204)


@router.get("/labels")
def list_labels(request: Request) -> list[dict[str, Any]]:
    """Every labelled video: procedure, role and segment count (no segments)."""
    return [{"video_id": lab.video_id, "procedure_id": lab.procedure_id,
             "role": lab.role.value, "segments": len(lab.segments),
             "updated_at": lab.updated_at} for lab in _labels(request).list()]


@router.get("/videos/{video_id}/labels")
def get_labels(request: Request, video_id: str) -> Labels:
    try:
        return _labels(request).get(video_id)
    except NotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc


@router.put("/videos/{video_id}/labels")
def put_labels(request: Request, video_id: str, labels: LabelsIn) -> Labels:
    if labels.video_id != video_id:
        raise HTTPException(422, detail="video_id in the body must match the URL")
    try:
        video = _videos(request).get(video_id)
        procedure = _procedures(request).get(labels.procedure_id)
        return _labels(request).put(labels, procedure=procedure, duration_s=video.duration_s)
    except (VideoNotFound, NotFound) as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except LabelError as exc:
        raise HTTPException(422, detail=str(exc)) from exc


# Saved graphs ---------------------------------------------------------------

@router.get("/graphs")
def list_graphs(request: Request) -> list[dict[str, Any]]:
    return _graphs(request).list()


@router.get("/graphs/{name}")
def get_graph(request: Request, name: str) -> dict[str, Any]:
    try:
        return _graphs(request).get(name).model_dump(mode="json", exclude_none=True)
    except GraphNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc


@router.put("/graphs/{name}")
def put_graph(request: Request, name: str, graph: GraphSpec) -> dict[str, Any]:
    try:
        saved = _graphs(request).put(name, graph)
    except GraphNotFound as exc:
        raise HTTPException(422, detail="graph names use letters, digits, - and _") from exc
    return saved.model_dump(mode="json", exclude_none=True)


@router.delete("/graphs/{name}", status_code=204)
def delete_graph(request: Request, name: str) -> Response:
    try:
        _graphs(request).delete(name)
    except GraphNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    return Response(status_code=204)


# Runs -----------------------------------------------------------------------

@router.post("/runs", status_code=202)
def start_run(request: Request, body: dict[str, Any]) -> dict[str, Any]:
    """Body: video_id plus either graph (inline) or graph_name; stride_s, max_side, store_events."""
    payload = dict(body)
    name = payload.pop("graph_name", None)
    if name is not None:
        try:
            payload["graph"] = _graphs(request).get(str(name)).model_dump(mode="json")
        except GraphNotFound as exc:
            raise HTTPException(404, detail=str(exc)) from exc
    try:
        run = _runs(request).submit(RunRequest.model_validate(payload))
    except VideoNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    except GraphError as exc:
        raise HTTPException(422, detail={"issues": [i.to_dict() for i in exc.issues]}) from exc
    except (RunError, ValueError) as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return run.model_dump(mode="json")


@router.get("/runs")
def list_runs(request: Request) -> list[dict[str, Any]]:
    return _runs(request).list()


@router.get("/runs/{run_id}")
def get_run(request: Request, run_id: str) -> dict[str, Any]:
    try:
        return _runs(request).get(run_id)
    except RunNotFound as exc:
        raise HTTPException(404, detail=str(exc)) from exc
