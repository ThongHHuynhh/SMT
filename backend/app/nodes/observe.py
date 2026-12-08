"""Typed VLM observations (plan: docs/vlm-fusion-plan.md).

``input.observations`` reads recorded observations in a replay (``vi replay-observations``),
so state, fusion and inspection logic runs deterministically without camera or model.
"""

from pydantic import BaseModel, Field

from app.platform.context import NodeContext
from app.platform.observations import ObservationBatch
from app.platform.registry import Port, Stage, node
from app.platform.types import PortType


class RecordedObservationsParams(BaseModel):
    cameras: list[str] = Field(default_factory=list, max_length=16, description=(
        "Only observations of these cameras (fused records: @fused). Empty: all."))


@node("input.observations", stage=Stage.INPUT, title="Recorded observations",
      params=RecordedObservationsParams,
      outputs=(Port("observations", PortType.OBSERVATIONS, description=(
          "Observations whose answer was ready by this tick, oldest first; empty when "
          "none.")),))
def recorded_observations(ctx: NodeContext, inputs: dict,
                          params: RecordedObservationsParams) -> dict:
    """Observations from a recorded file, each at the time its answer was ready.

    Only in a replay (``vi replay-observations``); a live or video run has no recorded
    observations and fails with a message. A file marked synthetic is a test fixture: its
    results never count as a model's.
    """
    reader = ctx.services.observations
    if reader is None:
        raise RuntimeError("no recorded observations here: run the graph with "
                           "`vi replay-observations <file> --graph <graph>`")
    items = tuple(o for o in reader.due(ctx.node_id, ctx.tick_ts)
                  if not params.cameras or o.camera_id in params.cameras)
    return {"observations": ObservationBatch(items)}
