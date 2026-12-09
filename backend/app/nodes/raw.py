"""Vision prompt (formerly Raw prompt): the escape hatch and its explicit mapping (C4).

``inference.raw_prompt`` asks the chosen vision model a user-written prompt about the
standard evidence. Free-text answers are kept for display, storage and replay only: nothing
reads prose as events. With a JSON schema (a checked subset, ``app.logic.schema_lite``) an
answer is valid only when it parses and matches; invalid, truncated and failed answers stay
apart. ``logic.map_observation`` is the only way a raw answer becomes an observation: a
declarative table from a field path to a predicate and value type, validated, no code.

A prompt or schema cannot reach tools, endpoints or side effects: the model gets pictures and
text, the server address stays the operator's ``VI_VLM_URL`` setting.
"""

import json
import logging
import re
import time
from dataclasses import replace
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.logic.schema_lite import check_schema, lookup, validate
from app.models.catalog import default_catalog
from app.nodes.logic import SafeName
from app.nodes.tasks import ModelParams, ask_with_limit
from app.platform.context import NodeContext
from app.platform.model_calls import record_call, record_verdict
from app.platform.observations import (
    MAX_PROMPT,
    MAX_RAW,
    MAX_TEXT,
    EvidenceBatch,
    Observation,
    ObservationBatch,
    RawResult,
    RawResultBatch,
    Validity,
    ValueType,
    policy_version,
    short_hash,
)
from app.platform.registry import AsyncPolicy, Port, Stage, node
from app.platform.types import PortType

log = logging.getLogger(__name__)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class RawPromptParams(ModelParams):
    prompt: str = Field(default="Describe what the worker is doing.", min_length=1,
                        max_length=2000, description="Your prompt, sent as written.")
    mode: Literal["text", "json"] = Field(default="text", description=(
        "text: the answer is kept as text (never turned into events). json: the answer must "
        "match JSON schema."))
    json_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {"sealed": {"type": "boolean"}},
                                 "required": ["sealed"], "additionalProperties": False},
        description="json: allowed keywords: type, properties, required, additionalProperties, "
                    "items, enum, minimum, maximum, minLength, maxLength, minItems, maxItems.")
    max_tokens: int = Field(default=256, ge=8, le=1024, description=(
        "Longest answer in tokens; a longer one is cut off and marked truncated. Sampling "
        "settings are not offered: answers are greedy, so the same input gives the same "
        "answer."))

    @field_validator("json_schema")
    @classmethod
    def _schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        check_schema(value)
        return value


def full_prompt(params: RawPromptParams) -> str:
    if params.mode == "json":
        return (f"{params.prompt}\nAnswer only with JSON matching this schema: "
                f"{json.dumps(params.json_schema, separators=(',', ':'))}")
    return params.prompt


def _result(ctx: NodeContext, params: RawPromptParams, item: Any, text: str, status: str,
            model_id: str, latency: float | None, completed: float,
            error: str | None) -> RawResult:
    prompt = full_prompt(params)
    schema_version = short_hash(params.json_schema) if params.mode == "json" else None
    if error is not None:
        validity, parsed, reason = Validity.FAILED, None, error
    elif status == "truncated":
        validity, parsed, reason = Validity.INVALID, None, "answer cut off at the token limit"
    elif params.mode == "text":
        validity, parsed, reason = Validity.VALID, None, "free text: kept, never mapped"
    else:
        try:
            data = json.loads(_FENCE.sub("", text.strip()).strip())
        except ValueError:
            data, problems = None, ["answer is not JSON"]
        else:
            problems = validate(params.json_schema, data)
        if problems:
            validity, parsed, reason = Validity.INVALID, None, "; ".join(problems)[:MAX_TEXT]
        else:
            validity, parsed, reason = Validity.VALID, data, ""
    return RawResult(
        request_id=item.request_id, evidence=item.without_images(), mode=params.mode,
        raw_text=text[:MAX_RAW], status=status, validity=validity, parsed=parsed, reason=reason,
        model_id=model_id[:128], prompt_version=short_hash([prompt]),
        schema_version=schema_version, prompt_text=prompt[:MAX_PROMPT], latency_s=latency,
        completed_ts=completed,
        provenance=item.provenance.__class__(**{**item.provenance.to_dict(),
                                                "node_id": ctx.node_id, "model_id": model_id,
                                                "prompt_version": short_hash([prompt]),
                                                "answer_schema": schema_version,
                                                "policy_version": policy_version(params)}))


def _raw_failed(ctx: NodeContext, inputs: dict, params: RawPromptParams, reason: str) -> dict:
    batch: EvidenceBatch | None = inputs.get("evidence")
    return {"raw_results": RawResultBatch(tuple(
        _result(ctx, params, i, "", "failed", params.model, None, ctx.tick_ts, reason)
        for i in (batch.items if batch else ())))}


@node("inference.raw_prompt", stage=Stage.INFERENCE, title="Vision prompt",
      params=RawPromptParams,
      inputs=(Port("evidence", PortType.EVIDENCE, description="Standard evidence."),),
      outputs=(Port("raw_results", PortType.RAW_RESULTS, description=(
          "Answer, status (completed, truncated, failed), versions, timing; with JSON, the "
          "validated fields.")),),
      asynchronous=AsyncPolicy(max_pending=4, timeout_s=90.0, on_failure=_raw_failed),
      warmup=lambda params: default_catalog.get("ask_image", params.model).build(params))
def raw_prompt(ctx: NodeContext, inputs: dict, params: RawPromptParams) -> dict:
    """Your own prompt about the evidence, for exploring. Text answers are shown and stored
    but never counted; JSON answers are validated and reach events only through Map
    observation. The prompt cannot call tools or other servers."""
    batch: EvidenceBatch = inputs["evidence"]
    model = default_catalog.get("ask_image", params.model).build(params)
    prompt = full_prompt(params)
    out = []
    for item in batch.items:
        started = time.monotonic()
        if not item.images:
            out.append(_result(ctx, params, item, "", "failed", params.model, None, ctx.tick_ts,
                               "evidence without pictures"))
            continue
        try:
            reply = ask_with_limit(model, item.images, prompt, params.timeout_s,
                                   params.max_tokens)
        except Exception as exc:  # noqa: BLE001 - reported in the result, never silent
            error = f"{type(exc).__name__}: {exc}"[:MAX_TEXT]
            result = _result(ctx, params, item, "", "failed", params.model, None,
                             ctx.tick_ts + time.monotonic() - started, error)
            out.append(_keep(ctx, item, prompt, result, None, error))
            continue
        status = "truncated" if getattr(reply, "truncated", False) else "completed"
        result = _result(ctx, params, item, reply.text, status, reply.model_id,
                         reply.latency_s, ctx.tick_ts + time.monotonic() - started, None)
        out.append(_keep(ctx, item, prompt, result, reply.latency_s, None))
    return {"raw_results": RawResultBatch(tuple(out))}


def _keep(ctx: NodeContext, item: Any, prompt: str, result: RawResult,
          latency: float | None, error: str | None) -> RawResult:
    """The call and its verdict in Results → Model calls (in memory only); the result
    carries the call's id."""
    call_id = record_call(ctx, camera_id=item.camera_id, frame_ts=item.t_end, prompt=prompt,
                          images=item.images, answer=result.raw_text, model_id=result.model_id,
                          latency_s=latency, error=error,
                          truncated=result.status == "truncated")
    record_verdict(ctx, call_id, verdict=result.validity.value, value=result.parsed,
                   reason=result.reason)
    return replace(result, call_id=call_id) if call_id else result


# --- explicit mapping -----------------------------------------------------------------------


class MapRule(BaseModel):
    path: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$",
                      description="Field in the JSON answer, e.g. sealed or lid.state.")
    predicate: SafeName = Field(description="Predicate name of the observation.")
    value_type: Literal["bool", "number", "choice"] = Field(default="bool")
    choices: str = Field(default="", max_length=400,
                         description="choice: allowed values separated by |.")


class MapParams(BaseModel):
    monitor_id: SafeName = Field(default="monitor", description="Monitor of the observations.")
    rules: list[MapRule] = Field(default_factory=lambda: [MapRule(path="sealed",
                                                                  predicate="package_sealed")],
                                 min_length=1, max_length=16,
                                 json_schema_extra={"x-widget": "table"},
                                 description="Field → predicate, one row each.")

    @model_validator(mode="after")
    def _choices(self) -> "MapParams":
        for rule in self.rules:
            if rule.value_type == "choice" and len([c for c in rule.choices.split("|") if c]) < 2:
                raise ValueError(f"rule {rule.path}: choice needs at least two choices")
        return self


def _mapped(rule: MapRule, field: Any) -> tuple[Validity, Any, str]:
    if field is None:
        return Validity.UNOBSERVABLE, None, f"{rule.path} is null"
    if rule.value_type == "bool":
        if isinstance(field, bool):
            return Validity.VALID, field, ""
    elif rule.value_type == "number":
        if isinstance(field, int | float) and not isinstance(field, bool):
            return Validity.VALID, float(field), ""
    else:
        allowed = [c for c in rule.choices.split("|") if c]
        if isinstance(field, str) and field in allowed:
            return Validity.VALID, field, ""
        return Validity.INVALID, None, f"{rule.path}={str(field)[:40]!r} not in {allowed}"
    return Validity.INVALID, None, f"{rule.path} is not a {rule.value_type}"


@node("logic.map_observation", stage=Stage.LOGIC, title="Map observation", params=MapParams,
      inputs=(Port("raw_results", PortType.RAW_RESULTS),),
      outputs=(Port("observations", PortType.OBSERVATIONS, description=(
          "One observation per rule and answer; anything not validated is never a value.")),))
def map_observation(ctx: NodeContext, inputs: dict, params: MapParams) -> dict:
    """Turns validated fields of raw JSON answers into standard observations, by a table.

    E.g. {"sealed": true} → predicate package_sealed = true → Confirm state → events. Text
    answers, invalid, truncated and failed answers give invalid or failed observations,
    never values; a missing field is invalid, a null one unobservable.
    """
    batch: RawResultBatch = inputs["raw_results"]
    types = {"bool": ValueType.BOOL, "number": ValueType.NUMBER, "choice": ValueType.CHOICE}
    out = []
    for r in batch.items:
        ev = r.evidence
        for k, rule in enumerate(params.rules):
            validity: Validity
            if r.validity is not Validity.VALID:
                validity, value, reason = r.validity, None, r.reason or r.status
            elif r.mode != "json":
                validity, value, reason = Validity.INVALID, None, "free text is never mapped"
            else:
                found, field = lookup(r.parsed, rule.path)
                validity, value, reason = (_mapped(rule, field) if found else
                                           (Validity.INVALID, None, f"{rule.path} missing"))
            out.append(Observation(
                observation_id=short_hash([r.request_id, ctx.node_id, k], 32),
                request_id=r.request_id, monitor_id=params.monitor_id,
                station_id=ev.station_id, entity_id=ev.entity_id, camera_id=ev.camera_id,
                source_session=ev.source_session, predicate=rule.predicate, value=value,
                value_type=types[rule.value_type], validity=validity, t_start=ev.t_start,
                t_end=ev.t_end, completed_ts=r.completed_ts, clock=ev.clock,
                uncertainty_s=ev.uncertainty_s, reason=reason[:MAX_TEXT], cycle_id=ev.cycle_id,
                inspection_id=ev.inspection_id, trigger_event_id=ev.trigger_event_id,
                evidence_ids=(ev.evidence_id,), frames=ev.frames,
                provenance=r.provenance.__class__(**{**r.provenance.to_dict(),
                                                     "node_id": ctx.node_id,
                                                     "policy_version": policy_version(params)}),
                synthetic=r.synthetic, window_id=ev.window_id, prompt=r.prompt_text,
                raw=r.raw_text[:MAX_TEXT]))
    return {"observations": ObservationBatch(tuple(out))}
