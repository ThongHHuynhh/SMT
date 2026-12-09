"""Task blocks over one shared vision-model runner (plan Part 2, C3).

``run_task`` builds the prompt from a task definition (``app.models.vlm_tasks``), asks the
model per evidence item and returns predictions; **Vision task** (``app.nodes.vision``) uses
it and reads the answers itself. ``inference.check_condition`` and
``inference.observe_actions`` are the older blocks whose predictions **Validate answers**
reads: hidden from the palette, kept so saved and deployed workflows run.
"""

import inspect
import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.models.catalog import default_catalog
from app.models.vlm import MAX_NEW_TOKENS
from app.models.vlm_tasks import (
    MAX_TOKENS,
    TEMPLATE,
    VALUE_TYPES,
    ActionDef,
    ActionTask,
    ConditionTask,
    StateTask,
    TaskSpec,
    evidence_problem,
    prompt,
    task_version,
)
from app.platform.context import NodeContext
from app.platform.model_calls import record_call
from app.platform.observations import (
    MAX_PROMPT,
    MAX_TEXT,
    EvidenceBatch,
    Prediction,
    PredictionBatch,
    short_hash,
)
from app.platform.registry import AsyncPolicy, Port, Stage, node
from app.platform.types import PortType

log = logging.getLogger(__name__)

TEXT_LIST: dict[str, Any] = {"x-widget": "list"}  # type: JsonDict for pydantic
TABLE: dict[str, Any] = {"x-widget": "table"}


class ModelParams(BaseModel):
    model: str = default_catalog.model_field(
        "ask_image", "qwen3-vl-2b", "Vision model (shared: loaded once for every block).")
    timeout_s: float = Field(default=60.0, gt=0, le=600, description=(
        "Give up on a window after this many seconds (the first also loads the model)."))
    device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto", description="In-process models only; auto uses the GPU if present.")
    retries: int = Field(default=1, ge=0, le=2, description=(
        "Ask again after an error (not after an unclear answer), while half the timeout is "
        "left."))

    @field_validator("model")
    @classmethod
    def _known_model(cls, value: str) -> str:
        return default_catalog.check("ask_image", value)


def ask_with_limit(model: Any, images: tuple[Any, ...], text: str, timeout_s: float,
                   max_tokens: int) -> Any:
    """Ask, passing the token limit only to models that take one (older test doubles and
    third-party models keep working with the default)."""
    head, more = images[0], tuple(images[1:])
    try:
        takes_limit = "max_tokens" in inspect.signature(model.ask).parameters
    except (TypeError, ValueError):
        takes_limit = False
    if takes_limit:
        return model.ask(head, text, timeout_s, more, max_tokens=max_tokens)
    if max_tokens > MAX_NEW_TOKENS:
        log.warning("model %s takes no token limit: a long answer may be cut off",
                    getattr(model, "model_id", "?"))
    return model.ask(head, text, timeout_s, more) if more else model.ask(head, text, timeout_s)


def run_task(ctx: NodeContext, batch: EvidenceBatch, params: ModelParams,
             task: TaskSpec) -> PredictionBatch:
    """The shared runner: one prompt per evidence item, built from the task and the number
    of pictures; evidence that cannot support the task fails without calling the model."""
    model = default_catalog.get("ask_image", params.model).build(params)
    version = task_version(task)
    spec = task.model_dump(mode="json")
    out = []
    for item in batch.items:
        text = prompt(task, len(item.images), item.context_frames)
        common: dict[str, Any] = dict(
            request_id=item.request_id, evidence=item.without_images(), predicate=task.name,
            value_type=VALUE_TYPES[task.kind], prompt_version=short_hash([TEMPLATE, text]),
            answer_schema=f"{task.kind}@{TEMPLATE}", task_spec={**spec, "version": version},
            prompt_text=text[:MAX_PROMPT],
            choices=tuple(s.name for s in task.states) if isinstance(task, StateTask) else ())
        started = time.monotonic()
        problem = evidence_problem(task, len(item.images)) if item.images else \
            "evidence without pictures"
        if problem is not None:
            out.append(Prediction(raw_text="", model_id=params.model, latency_s=None,
                                  completed_ts=ctx.tick_ts, error=f"evidence: {problem}",
                                  **common))
            continue
        reply, attempt, error = None, 0, ""
        while reply is None and attempt <= params.retries:
            attempt += 1
            try:
                reply = ask_with_limit(model, item.images, text, params.timeout_s,
                                       MAX_TOKENS[task.kind])
            except Exception as exc:  # noqa: BLE001 - reported in the prediction, never silent
                error = f"{type(exc).__name__}: {exc}"[:MAX_TEXT]
                log.warning("%s: no answer for window %s (attempt %d): %s", ctx.node_id,
                            item.window_id, attempt, exc)
                if time.monotonic() - started > params.timeout_s / 2:
                    break  # no time left for another try within the timeout
        if reply is None:
            call_id = record_call(ctx, camera_id=item.camera_id, frame_ts=item.t_end,
                                  prompt=text, images=item.images, model_id=params.model,
                                  error=f"{error} (attempt {attempt})")
            out.append(Prediction(raw_text="", model_id=params.model, latency_s=None,
                                  completed_ts=ctx.tick_ts + time.monotonic() - started,
                                  attempt=attempt, error=error, call_id=call_id, **common))
            continue
        truncated = bool(getattr(reply, "truncated", False))
        call_id = record_call(ctx, camera_id=item.camera_id, frame_ts=item.t_end, prompt=text,
                              images=item.images, answer=reply.text, model_id=reply.model_id,
                              latency_s=reply.latency_s, truncated=truncated)
        out.append(Prediction(raw_text=reply.text[:MAX_TEXT * 4], model_id=reply.model_id[:128],
                              attempt=attempt, call_id=call_id,
                              latency_s=reply.latency_s,
                              completed_ts=ctx.tick_ts + time.monotonic() - started,
                              truncated=truncated, **common))
    return PredictionBatch(tuple(out))


def failed_predictions(task_of: Any) -> Any:
    def report(ctx: NodeContext, inputs: dict, params: Any, reason: str) -> dict:
        batch: EvidenceBatch | None = inputs.get("evidence")
        task = task_of(params)
        version = task_version(task)
        return {"predictions": PredictionBatch(tuple(
            Prediction(request_id=i.request_id, evidence=i.without_images(), predicate=task.name,
                       value_type=VALUE_TYPES[task.kind], raw_text="", model_id=params.model,
                       prompt_version="", answer_schema=f"{task.kind}@{TEMPLATE}",
                       latency_s=None, completed_ts=ctx.tick_ts, error=reason,
                       task_spec={**task.model_dump(mode="json"), "version": version})
            for i in (batch.items if batch else ())))}
    return report


def warm_model(params: Any) -> None:
    default_catalog.get("ask_image", params.model).build(params)


EVIDENCE_IN = (Port("evidence", PortType.EVIDENCE, description=(
    "Standard evidence: pictures with frame ids, capture times, regions and session.")),)
PREDICTIONS_OUT = (Port("predictions", PortType.PREDICTIONS, description=(
    "The raw answer per window with its task version; read it with Validate answers.")),)


# --- condition ------------------------------------------------------------------------------


class CheckConditionParams(ModelParams):
    name: str = Field(default="condition", min_length=1, max_length=48,
                      description="Predicate name, e.g. lid_closed.")
    condition: str = Field(default="The lid of the item is closed.", min_length=1,
                           max_length=300, description="The condition, as a statement.")
    definition: str = Field(default="", max_length=400, description="What counts as true.")
    evidence: str = Field(default="", max_length=400, description=(
        "What must be visible to decide; otherwise unknown."))
    examples: list[str] = Field(default_factory=list, max_length=6,
                                json_schema_extra=TEXT_LIST, description="Short examples.")

    def task(self) -> ConditionTask:
        return ConditionTask(name=self.name, condition=self.condition,
                             definition=self.definition, evidence=self.evidence,
                             examples=self.examples)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        ConditionTask(name=value)
        return value


@node("inference.check_condition", stage=Stage.INFERENCE, title="Check condition",
      params=CheckConditionParams, inputs=EVIDENCE_IN, outputs=PREDICTIONS_OUT,
      asynchronous=AsyncPolicy(max_pending=4, timeout_s=60.0,
                               on_failure=failed_predictions(lambda p: p.task())),
      warmup=warm_model, hidden=True)
def check_condition(ctx: NodeContext, inputs: dict, params: CheckConditionParams) -> dict:
    """Is a condition true in the region? true, false or unknown (never a guess)."""
    return {"predictions": run_task(ctx, inputs["evidence"], params, params.task())}


# --- actions --------------------------------------------------------------------------------


class ObserveActionsParams(ModelParams):
    name: str = Field(default="actions", min_length=1, max_length=48,
                      description="Name of this action set.")
    actions: list[ActionDef] = Field(default=ActionTask().actions, min_length=1,
                                     max_length=8, json_schema_extra=TABLE, description=(
                                         "Actions with definition, when completed, and what "
                                         "is not it."))
    ambiguity: str = Field(default=ActionTask().ambiguity, max_length=400,
                           description="What the model should do when unsure.")
    examples: list[str] = Field(default_factory=list, max_length=6,
                                json_schema_extra=TEXT_LIST, description="Short examples.")
    min_frames: int = Field(default=3, ge=2, le=16, description=(
        "Fewest pictures per window: one picture cannot show an action."))

    def task(self) -> ActionTask:
        return ActionTask(name=self.name, actions=self.actions, ambiguity=self.ambiguity,
                          examples=self.examples, min_frames=self.min_frames)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        ActionTask(name=value)
        return value


@node("inference.observe_actions", stage=Stage.INFERENCE, title="Observe actions",
      params=ObserveActionsParams, inputs=EVIDENCE_IN, outputs=PREDICTIONS_OUT,
      asynchronous=AsyncPolicy(max_pending=4, timeout_s=90.0,
                               on_failure=failed_predictions(lambda p: p.task())),
      warmup=warm_model, hidden=True)
def observe_actions(ctx: NodeContext, inputs: dict, params: ObserveActionsParams) -> dict:
    """Which of the defined actions happen in the window: zero or more candidates, each with
    its phase (started, ongoing, completed) and the pictures that show it. Times and ids
    come from the frames, never from the model."""
    return {"predictions": run_task(ctx, inputs["evidence"], params, params.task())}
