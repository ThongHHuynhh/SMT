"""Async nodes: a slow model runs on a worker, the tick never waits, results and reports come
out in submission order, nothing is dropped silently, and close/reset stop all of it.

Deterministic: jobs block on a gate the test opens, the job clock is a fake the test moves,
and every wait is for a job state, never for a fixed time."""

import math
import threading
import time

import pytest
from pydantic import BaseModel

import app.platform.async_jobs as async_jobs
from app.platform.context import ExecutionMode, NodeSkip, Services
from app.platform.engine import Engine, NodeStatus
from app.platform.graph import GraphError, compile_graph, parse_graph
from app.platform.registry import AsyncPolicy, Port, Registry, Stage, valid_timeout
from app.platform.types import PortType

SIG, EVENTS = PortType.SIGNAL, PortType.EVENTS


class Gate:
    def __init__(self) -> None:
        self.release = threading.Semaphore(0)
        self.started: list[float] = []
        self.finished: list[float] = []
        self.fail_on: set[float] = set()
        self.skip_job_on: set[float] = set()
        self.bad_output_on: set[float] = set()
        self.no_input_on: set[float] = set()
        self.empty_on: set[float] = set()


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class SlowParams(BaseModel):
    timeout_s: float = 5.0


def report(ctx, inputs, params, reason):
    return {"events": [{"kind": "failed", "trigger": ctx.tick_ts, "reason": reason}]}


@pytest.fixture
def gate():
    gate = Gate()
    yield gate
    for _ in range(50):  # never leave a worker blocked after a test
        gate.release.release()


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(async_jobs, "time", fake)
    return fake


@pytest.fixture
def registry(gate: Gate) -> Registry:
    reg = Registry()

    @reg.node("value", stage=Stage.INPUT, title="Value", outputs=(Port("out", SIG),))
    def value(ctx, inputs, params):
        if ctx.tick_ts in gate.no_input_on:
            raise NodeSkip("no frame")
        return {"out": ctx.tick_ts}

    @reg.node("slow", stage=Stage.INFERENCE, title="Slow", params=SlowParams,
              inputs=(Port("in", SIG),), outputs=(Port("events", EVENTS),),
              asynchronous=AsyncPolicy(max_pending=2, on_failure=report))
    def slow(ctx, inputs, params):
        gate.started.append(inputs["in"])
        gate.release.acquire()
        gate.finished.append(inputs["in"])
        if inputs["in"] in gate.fail_on:
            raise ValueError("model crashed")
        if inputs["in"] in gate.skip_job_on:
            raise NodeSkip("nothing to ask")
        if inputs["in"] in gate.bad_output_on:
            return {"events": 123}
        if inputs["in"] in gate.empty_on:
            return {}
        return {"events": [{"kind": "answer", "trigger": ctx.tick_ts}]}

    @reg.node("count", stage=Stage.LOGIC, title="Count",
              inputs=(Port("events", EVENTS),), outputs=(Port("out", SIG),))
    def count(ctx, inputs, params):
        return {"out": len(inputs["events"])}

    return reg


def graph(timeout_s=5.0) -> dict:
    return {"schema_version": 1, "name": "g", "nodes": [
        {"id": "v", "type": "value"},
        {"id": "s", "type": "slow", "params": {"timeout_s": timeout_s}},
        {"id": "c", "type": "count"},
    ], "edges": [
        {"source": "v", "source_port": "out", "target": "s", "target_port": "in"},
        {"source": "s", "source_port": "events", "target": "c", "target_port": "events"},
    ]}


@pytest.fixture
def make(registry):
    engines: list[Engine] = []

    def build(*, inline: bool = False, timeout_s: float = 5.0) -> Engine:
        eng = Engine(compile_graph(parse_graph(graph(timeout_s)), registry), Services(),
                     ExecutionMode.PREVIEW, async_inline=inline)
        engines.append(eng)
        return eng

    yield build
    for eng in engines:
        eng.close()


def wait_until(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting"
        time.sleep(0.002)


def triggers(result) -> list[float]:
    return [e["trigger"] for e in result.outputs.get("s", {}).get("events", [])]


def idle_tick(eng: Engine, gate: Gate, ts: float):
    gate.no_input_on.add(ts)
    return eng.tick(ts)


def test_the_tick_does_not_wait_and_the_result_comes_later(make, gate):
    eng = make()
    first = eng.tick(1.0)
    assert first.runs["s"].status is NodeStatus.OK and first.runs["s"].message == "1 pending"
    assert first.runs["c"].status is NodeStatus.SKIPPED  # nothing finished yet

    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    second = idle_tick(eng, gate, 2.0)  # no new input: still emits the finished job
    assert second.outputs["s"]["events"] == [{"kind": "answer", "trigger": 1.0}]
    assert second.outputs["c"]["out"] == 1  # downstream sees it in the same tick
    assert second.runs["s"].status is NodeStatus.OK


def test_finished_jobs_are_taken_before_a_new_one_is_refused(make, gate):
    eng = make()
    eng.tick(1.0)
    eng.tick(2.0)
    gate.release.release()
    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    third = eng.tick(3.0)  # the queue (max 2) is free again once 1 and 2 are taken
    assert triggers(third) == [1.0, 2.0]
    assert third.runs["s"].status is NodeStatus.OK


def test_a_refused_job_reports_in_turn_behind_older_jobs(make, gate):
    eng = make()
    eng.tick(1.0)
    eng.tick(2.0)
    third = eng.tick(3.0)  # max_pending is 2
    assert third.runs["s"].status is NodeStatus.FAILED
    assert "skipped: 2 jobs still pending (max 2)" in third.runs["s"].message
    assert "s" not in third.outputs  # its report waits behind jobs 1 and 2
    gate.release.release()
    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    out = idle_tick(eng, gate, 4.0)
    assert triggers(out) == [1.0, 2.0, 3.0]
    assert out.outputs["s"]["events"][2]["kind"] == "failed"


def test_a_crash_is_reported_through_the_node(make, gate):
    gate.fail_on.add(1.0)
    eng = make()
    eng.tick(1.0)
    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    out = idle_tick(eng, gate, 2.0)
    assert out.runs["s"].status is NodeStatus.FAILED
    assert "failed: ValueError: model crashed" in out.runs["s"].message
    assert out.outputs["s"]["events"][0]["reason"].startswith("failed: ValueError")


def test_an_output_that_is_not_a_list_is_a_reported_failure(make, gate):
    gate.bad_output_on.add(1.0)
    eng = make()
    eng.tick(1.0)
    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    out = idle_tick(eng, gate, 2.0)
    assert "must be a list" in out.runs["s"].message
    assert out.outputs["s"]["events"][0]["kind"] == "failed"


def test_a_skip_inside_the_job_keeps_its_reason(make, gate):
    gate.skip_job_on.add(1.0)
    eng = make()
    eng.tick(1.0)
    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    out = idle_tick(eng, gate, 2.0)
    assert out.runs["s"].status is NodeStatus.SKIPPED
    assert out.runs["s"].message == "nothing to ask"


def test_a_stuck_job_times_out_and_the_jobs_behind_it_still_run(make, gate, clock):
    eng = make(timeout_s=1.0)
    eng.tick(1.0)
    wait_until(lambda: gate.started == [1.0])  # job 1 runs and hangs
    eng.tick(2.0)  # waits behind it
    clock.now = 5.0
    out = idle_tick(eng, gate, 3.0)
    assert "timed out after 1 s" in out.runs["s"].message
    assert out.outputs["s"]["events"][0]["kind"] == "failed"
    wait_until(lambda: gate.started == [1.0, 2.0])  # job 2 moved to a fresh worker
    gate.release.release()  # one permit: whichever worker takes it, job 1's result is dropped
    gate.release.release()
    wait_until(lambda: len(gate.finished) == 2 and eng.pending_jobs() == 0)
    later = idle_tick(eng, gate, 4.0)
    assert triggers(later) == [2.0]


def test_a_job_that_finished_too_late_counts_as_timed_out(make, gate, clock):
    eng = make(timeout_s=1.0)
    eng.tick(1.0)
    wait_until(lambda: gate.started == [1.0])
    clock.now = 3.0  # it finishes 3 s after it started
    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    out = idle_tick(eng, gate, 2.0)
    assert "timed out after 1 s" in out.runs["s"].message
    assert [e["kind"] for e in out.outputs["s"]["events"]] == ["failed"]


def test_too_many_stuck_jobs_refuse_new_jobs(make, gate, clock):
    eng = make(timeout_s=1.0)
    for n in range(async_jobs.MAX_STUCK_JOBS):
        ts = float(n + 1)
        eng.tick(ts)
        wait_until(lambda ts=ts: gate.started[-1:] == [ts])
        clock.now += 5.0
        idle_tick(eng, gate, ts + 0.5)  # times it out; its thread stays stuck
    out = eng.tick(10.0)
    assert out.runs["s"].status is NodeStatus.FAILED
    assert "earlier jobs are stuck" in out.runs["s"].message


def test_no_replacement_worker_past_the_stuck_limit(make, gate, clock):
    eng = make(timeout_s=1.0)
    eng.tick(1.0)
    wait_until(lambda: gate.started == [1.0])
    eng.tick(2.0)  # waits behind job 1
    clock.now = 5.0
    idle_tick(eng, gate, 2.5)  # job 1 abandoned (1 stuck); job 2 moves to a new worker
    wait_until(lambda: gate.started == [1.0, 2.0])
    eng.tick(3.0)  # waits behind job 2
    clock.now = 10.0
    out = idle_tick(eng, gate, 3.5)  # job 2 abandoned (2 stuck): job 3 must not get a thread
    assert "timed out" in out.runs["s"].message
    assert "earlier jobs are stuck" in out.runs["s"].message  # job 3 reported right behind
    assert triggers(out) == [2.0, 3.0]
    assert [e["kind"] for e in out.outputs["s"]["events"]] == ["failed", "failed"]
    assert eng._async.stuck_jobs() == async_jobs.MAX_STUCK_JOBS
    assert gate.started == [1.0, 2.0]
    alive = [t for t in threading.enumerate() if t.name == "vi-async" and t.is_alive()]
    assert len(alive) <= async_jobs.MAX_STUCK_JOBS


def test_skips_show_even_when_a_new_job_goes_out(make, gate):
    inline = make(inline=True)
    gate.skip_job_on.add(1.0)
    gate.release.release()
    out = inline.tick(1.0)
    assert out.runs["s"].status is NodeStatus.SKIPPED and out.runs["s"].message == "nothing to ask"

    eng = make()
    gate.skip_job_on.add(2.0)
    eng.tick(2.0)
    gate.release.release()
    wait_until(lambda: eng.pending_jobs() == 0)
    mixed = eng.tick(3.0)  # job 2 skipped, job 3 submitted
    assert mixed.runs["s"].status is NodeStatus.SKIPPED
    assert mixed.runs["s"].message == "nothing to ask; 1 pending"


def test_close_releases_every_job(make, gate):
    eng = make()
    eng.tick(1.0)
    wait_until(lambda: gate.started == [1.0])
    eng.tick(2.0)
    eng.close()
    assert eng.pending_jobs() == 0 and eng._async._jobs == {}


def test_resets_cannot_start_unlimited_threads(make, gate):
    eng = make()
    for n in range(async_jobs.MAX_STUCK_JOBS):
        ts = float(n + 1)
        eng.tick(ts)
        wait_until(lambda ts=ts: gate.started[-1:] == [ts])
        eng.reset_state()  # the running call keeps its thread and counts as stuck
    out = eng.tick(9.0)
    assert "earlier jobs are stuck" in out.runs["s"].message
    assert gate.started == [1.0, 2.0]


def test_a_late_result_of_an_abandoned_job_is_not_kept(make, gate, clock):
    gate.fail_on.add(1.0)
    eng = make(timeout_s=1.0)
    eng.tick(1.0)
    wait_until(lambda: gate.started == [1.0])
    clock.now = 5.0
    idle_tick(eng, gate, 2.0)  # abandoned
    (job,) = eng._async._abandoned
    gate.release.release()  # it now raises: the traceback must not be stored
    wait_until(lambda: job.state is async_jobs.JobState.DONE)
    assert job.discarded and job.error is None and job.outputs is None and job.inputs is None
    assert eng._async.stuck_jobs() == 0


def test_deferred_reports_are_bounded(make, gate):
    eng = make()
    eng.tick(1.0)
    eng.tick(2.0)  # 2 pending (the max)
    eng.tick(3.0)
    eng.tick(4.0)  # 2 refused reports wait behind jobs 1 and 2
    fifth = eng.tick(5.0)  # past the bound: emitted at once, out of turn, not lost
    assert triggers(fifth) == [5.0]
    assert len(eng._async._jobs["s"]) == 4


def test_a_job_that_returns_nothing_leaves_downstream_skipped(make, gate):
    gate.empty_on.add(1.0)
    gate.release.release()
    out = make(inline=True).tick(1.0)
    assert out.runs["s"].status is NodeStatus.OK
    assert "s" not in out.outputs and out.runs["c"].status is NodeStatus.SKIPPED


def test_reset_drops_waiting_jobs_before_they_run(make, gate):
    eng = make()
    eng.tick(1.0)
    wait_until(lambda: gate.started == [1.0])
    eng.tick(2.0)  # waiting behind job 1
    eng.reset_state()  # a redeploy
    assert eng.pending_jobs() == 0
    gate.release.release()
    wait_until(lambda: gate.finished == [1.0])
    assert "s" not in idle_tick(eng, gate, 3.0).outputs  # job 1's result is dropped
    assert gate.started == [1.0]  # job 2 never ran


def test_close_stops_output_while_a_job_runs(make, gate):
    eng = make()
    eng.tick(1.0)
    wait_until(lambda: gate.started == [1.0])
    started = time.perf_counter()
    eng.close()
    assert time.perf_counter() - started < 0.5
    gate.release.release()
    wait_until(lambda: gate.finished == [1.0])
    after = eng.tick(2.0)
    assert "s" not in after.outputs
    assert after.runs["s"].message == "the engine is stopping"
    assert gate.started == [1.0]  # no new job after close


def test_close_returns_at_once_while_a_tick_is_stuck(make, gate):
    eng = make(inline=True)  # inline: the tick itself blocks inside the handler
    worker = threading.Thread(target=eng.tick, args=(1.0,), daemon=True)
    worker.start()
    wait_until(lambda: gate.started == [1.0])
    started = time.perf_counter()
    eng.close()
    assert time.perf_counter() - started < 0.5
    gate.release.release()
    worker.join(5)
    gate.release.release()
    assert "s" not in eng.tick(2.0).outputs and gate.started == [1.0]


def test_inline_mode_runs_the_job_in_the_tick_with_the_same_reports(make, gate):
    eng = make(inline=True)
    gate.release.release()
    out = eng.tick(1.0)
    assert triggers(out) == [1.0] and out.outputs["c"]["out"] == 1
    gate.fail_on.add(2.0)
    gate.release.release()
    failed = eng.tick(2.0)
    assert failed.runs["s"].status is NodeStatus.FAILED
    assert failed.outputs["s"]["events"][0]["kind"] == "failed"
    assert eng.pending_jobs() == 0


def test_registration_and_compile_rules(registry):
    reg = Registry()
    with pytest.raises(ValueError, match="cannot keep state"):
        reg.node("a", stage=Stage.LOGIC, title="A", outputs=(Port("events", EVENTS),),
                 state=lambda p: {}, asynchronous=AsyncPolicy())(lambda c, i, p: {})
    with pytest.raises(ValueError, match="must be one of"):
        reg.node("b", stage=Stage.LOGIC, title="B", outputs=(Port("out", SIG),),
                 asynchronous=AsyncPolicy())(lambda c, i, p: {})
    for bad in (AsyncPolicy(max_pending=0), AsyncPolicy(timeout_s=math.nan)):
        with pytest.raises(ValueError, match="finite timeout_s"):
            reg.node(f"c{id(bad)}", stage=Stage.LOGIC, title="C",
                     outputs=(Port("events", EVENTS),), asynchronous=bad)(lambda c, i, p: {})
    assert not valid_timeout(10**1000) and not valid_timeout(True) and valid_timeout(2)
    for bad_timeout in (0, -1, math.nan, math.inf):
        with pytest.raises(GraphError, match="timeout_s must be a finite number"):
            compile_graph(parse_graph(graph(bad_timeout)), registry)


def test_catalogue_marks_async_nodes(registry):
    nodes = {n["type"]: n for n in registry.catalog()["nodes"]}
    assert nodes["slow"]["async"] == {"max_pending": 2, "timeout_s": 30.0}
    assert nodes["value"]["async"] is None
