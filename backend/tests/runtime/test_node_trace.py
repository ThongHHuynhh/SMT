"""Live → Workflow: what each node got and gave, its result rows and the model calls behind
them, in memory only. A fake model: logic only, never model accuracy."""

import json

import numpy as np
from nodes.test_ask_nodes import zone_event
from runtime.test_call_log import condition_graph, judged
from test_continuous import WINDOW, vision  # noqa: F401 - fixture
from test_editor_run import client, upload, wait  # noqa: F401 - fixture
from videos import write_test_video

import app.nodes  # noqa: F401 - registers built-in nodes
from app.platform.context import Services
from app.platform.engine import Engine, NodeRun, NodeStatus, TickResult
from app.platform.graph import compile_graph, parse_graph
from app.platform.registry import default_registry
from app.platform.types import Answer, Event, EventCategory, Frame, VerificationStatus
from app.runtime.call_log import ModelCallLog
from app.runtime.frame_buffer import FrameBuffer
from app.runtime.node_trace import NodeTrace
from app.runtime.result_rows import rows_of

EDGES = (("win", "clip", "cw", "clip"), ("cw", "evidence", "act", "evidence"),
         ("act", "predictions", "val", "predictions"),
         ("val", "observations", "track", "observations"),
         ("track", "occurrences", "final", "occurrences"))


def action_graph() -> dict:
    return {"nodes": [
        {"id": "win", "type": "input.window", "params": {"camera_id": "cam0", "seconds": 3}},
        {"id": "cw", "type": "select.continuous_window", "params": {**WINDOW,
                                                                    "policy": "complete"}},
        {"id": "act", "type": "inference.observe_actions"},
        {"id": "val", "type": "logic.validate_observations"},
        {"id": "track", "type": "logic.track_occurrences"},
        {"id": "final", "type": "logic.finalize_occurrences",
         "params": {"confirm_n": 2, "settle_s": 1}}],
        "edges": [{"source": a, "source_port": sp, "target": b, "target_port": tp}
                  for a, sp, b, tp in EDGES]}


def run_actions(vision, trace_of=lambda g: NodeTrace(g)):  # noqa: F811
    vision.text = lambda n: json.dumps({"actions": [
        {"action": "release", "phase": "completed", "pictures": [2, 3]}]}) \
        if 3 <= n <= 5 else '{"actions": []}'
    log = ModelCallLog()
    compiled = compile_graph(parse_graph(action_graph()), default_registry)
    buffer = FrameBuffer("cam0", max_seconds=4)
    engine = Engine(compiled, Services(frames={"cam0": buffer},
                                       model_calls=log.scope("live", "r1", "station-1")))
    trace = trace_of(compiled)
    for k in range(120):
        buffer.append(Frame("cam0", k, k / 10, np.zeros((24, 32, 3), np.uint8), "s1"))
        if k % 5 == 4:
            trace.add(engine.tick(k / 10))
    return trace, log


def test_a_confirmed_action_links_back_to_the_model_calls_that_saw_it(vision):  # noqa: F811
    trace, log = run_actions(vision)
    final = trace.results(["final"])
    [confirmed] = [r for r in final if r["verdict"] == "confirmed"]
    assert (confirmed["kind"], confirmed["label"], confirmed["node_id"]) == (
        "action", "release", "final")  # one row per decision: its event is not listed again
    assert not [r for r in final if r["kind"] == "event"
                and r.get("occurrence_id") == confirmed["occurrence_id"]]
    assert "distinct confirmations" in confirmed["reason"]
    assert len(confirmed["call_ids"]) >= 2
    for call_id in confirmed["call_ids"]:
        call = log.get(call_id)
        assert call is not None and '"release"' in call["answer"]
    actions = [r for r in trace.results(["track"]) if r["kind"] == "action"]
    assert actions and all(r["call_ids"] for r in actions)
    observations = [r for r in trace.results(["val"]) if r["value"] == "release"]
    assert observations[0]["verdict"] == "valid" and len(observations[0]["call_ids"]) == 1


def test_history_shows_each_nodes_inputs_from_the_same_tick(vision):  # noqa: F811
    trace, _ = run_actions(vision)
    history = trace.history("val")
    assert history is not None and history["type"] == "logic.validate_observations"
    tick = history["ticks"][0]  # newest first
    assert list(tick["inputs"]) == ["predictions ← act.predictions"]
    assert "observations" in tick["outputs"]
    assert history["ticks"] == sorted(history["ticks"], key=lambda t: -t["seq"])
    assert trace.history("act")["asynchronous"] is True
    assert trace.history("nope") is None
    assert trace.history("val", after=tick["seq"])["ticks"] == []
    skipped = trace.history("final", include_skipped=True)["ticks"]
    assert len(skipped) >= len(trace.history("final")["ticks"])
    nodes = trace.nodes()["nodes"]
    assert nodes["cw"]["picture"] is True and trace.picture("cw") is not None
    assert nodes["val"]["status"] == "ok" and "observations" in nodes["val"]["summary"]


def test_old_ticks_are_dropped_and_a_skip_keeps_the_last_result():
    graph = compile_graph(parse_graph({"nodes": [{"id": "m", "type": "input.window"}]}),
                          default_registry)
    now = [0.0]
    trace = NodeTrace(graph, keep_s=10, clock=lambda: now[0])
    for k in range(5):
        now[0] = k * 4.0
        result = TickResult(float(k))
        result.runs["m"] = NodeRun(NodeStatus.OK, 1.0)
        result.outputs["m"] = {"clip": [zone_event(float(k))]}
        trace.add(result)
    assert [t["seq"] for t in trace.history("m")["ticks"]] == [5, 4, 3]  # 16, 12, 8 s
    skipped = TickResult(9.0)
    skipped.runs["m"] = NodeRun(NodeStatus.SKIPPED, 0.0, "no value")
    trace.add(skipped)
    assert trace.nodes()["nodes"]["m"]["status"] == "ok"


def test_rows_say_verdict_value_why_and_calls():
    event = Event(EventCategory.STATE_CHECKED, 3.0, "cam0",
                  verification=VerificationStatus.DEVIATION, observed_action="lid",
                  evidence={"read_as": "no", "reason": "answered no"},
                  subject="object:mug", track_id="7", zone_id="exit", call_ids=("c1",))
    [row] = rows_of([event])
    assert (row["label"], row["verdict"], row["value"], row["reason"]) == (
        "state_checked · lid", "deviation", "no", "answered no")
    assert row["who"] == "object:mug · #7 · exit" and row["call_ids"] == ["c1"]
    answer = Answer(event, 3.5, "Is it closed?", "", "m", None, "timed out", call_id="c2")
    [a] = rows_of([answer])
    assert (a["verdict"], a["reason"], a["call_ids"]) == ("failed", "timed out", ["c2"])
    assert rows_of({"not": "a result"}) == [] and rows_of(np.zeros(3)) == []
    assert event == Event(**{**{f: getattr(event, f) for f in (
        "category", "ts", "camera_id", "event_id", "verification", "observed_action",
        "evidence", "subject", "track_id", "zone_id")}, "call_ids": ()})


def test_live_nodes_history_results_and_picture_over_http(vision, client, tmp_path):  # noqa: F811
    vision.text = "No."
    assert client.get("/v1/live/results", params={"node": "check"}).status_code == 404
    video = upload(client, write_test_video(tmp_path / "v.avi", frames=150), "v.avi")["id"]
    assert client.post("/v1/deployments",
                       json={"graph": condition_graph(video)}).status_code == 201
    client.put("/v1/live/config", json={"source": "7", "max_side": None, "stride_s": 0.2})
    client.post("/v1/live/start")
    try:
        assert wait(lambda: judged(client, "live"))
        assert wait(lambda: client.get("/v1/live/results", params={"node": "check"})
                    .json()["rows"])
    finally:
        client.post("/v1/live/stop")
    nodes = client.get("/v1/live/nodes")
    assert nodes.headers["cache-control"] == "no-store"
    body = nodes.json()
    assert body["revision"] == 1 and body["nodes"]["lid"]["status"] in ("ok", "skipped")
    rows = client.get("/v1/live/results", params={"node": "check"}).json()["rows"]
    row = rows[0]
    assert (row["label"], row["verdict"], row["value"], row["node_id"]) == (
        "lid_closed", "valid", False, "check")
    call = client.get(f"/v1/model-calls/{row['call_ids'][0]}")
    assert call.status_code == 200 and call.json()["answer"] == "No."
    assert client.get("/v1/model-calls/nope").status_code == 404
    history = client.get("/v1/live/nodes/check/history", params={"limit": 5}).json()
    assert history["ticks"] and "predictions ← lid.predictions" in history["ticks"][0]["inputs"]
    assert client.get("/v1/live/nodes/nope/history").status_code == 404
    pic = client.get("/v1/live/nodes/win/picture", params={"side": 64})
    assert pic.status_code == 200 and pic.headers["cache-control"] == "no-store"
    assert client.get("/v1/live/nodes/check/picture").status_code == 404
