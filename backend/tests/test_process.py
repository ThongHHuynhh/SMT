"""F5: process engine over step events (recipe order, cycles, missing and repeated steps)."""

import pytest
from pydantic import ValidationError

import app.nodes  # noqa: F401 - registers built-in nodes
from app.logic.process import CycleManager, RecipeStep
from app.nodes.process import ProcessParams
from app.platform.context import ExecutionMode, NodeContext, Services
from app.platform.registry import default_registry
from app.platform.types import Event, EventCategory, VerificationStatus

C = EventCategory
V = VerificationStatus
STEPS = ["pick", "move", "lid", "rotate", "flip", "place"]


def start(step: str, ts: float) -> Event:
    return Event(C.ACTION_STARTED, ts, "cam0", observed_action=step)


def done(step: str, ts: float) -> Event:
    return Event(C.ACTION_COMPLETED, ts, "cam0", observed_action=step)


def manager(optional: tuple[str, ...] = (), repeats: dict[str, int] | None = None,
            timeout_s: float = 60.0) -> CycleManager:
    repeats = repeats or {}
    return CycleManager([RecipeStep(s, s in optional, repeats.get(s, 1)) for s in STEPS],
                        recipe_id="cyl", timeout_s=timeout_s)


def cycle(steps: list[str], t0: float = 0.0) -> list[Event]:
    """Start/complete events, one step every 2 s."""
    out = []
    for i, s in enumerate(steps):
        out += [start(s, t0 + 2 * i), done(s, t0 + 2 * i + 1.5)]
    return out


def kinds(events: list[Event]) -> list[tuple[str, str | None]]:
    return [(e.category.value, e.expected_action or e.observed_action) for e in events]


def test_a_correct_cycle_is_one_verified_product():
    out = manager().feed(20.0, cycle(STEPS))
    assert kinds(out) == [("cycle_started", "pick"), ("product_completed", None)]
    product = out[-1]
    assert product.verification is V.VERIFIED and product.recipe_id == "cyl"
    assert product.cycle_id == out[0].cycle_id and product.cycle_id.startswith("cyl-")
    assert product.evidence["steps"] == STEPS and product.evidence["seconds"] == 11.5
    assert product.ts == 11.5  # when the last step completed


def test_a_skipped_step_is_reported_when_a_later_step_starts():
    out = manager().feed(20.0, cycle(["pick", "move", "rotate", "flip", "place"]))
    assert kinds(out) == [("cycle_started", "pick"), ("possible_missing_step", "lid"),
                          ("product_completed", None)]
    missing = out[1]
    assert missing.ts == 4.0 and missing.verification is V.DEVIATION  # when rotate started
    assert out[-1].verification is V.DEVIATION
    assert out[-1].evidence["deviations"] == ["missing lid"]


def test_optional_steps_may_be_skipped():
    out = manager(optional=("rotate",)).feed(20.0, cycle(["pick", "move", "lid", "flip", "place"]))
    assert [e.category for e in out] == [C.CYCLE_STARTED, C.PRODUCT_COMPLETED]
    assert out[-1].verification is V.VERIFIED


def test_out_of_order_and_unknown_steps_are_unexpected():
    events = cycle(["pick", "move", "lid"]) + [start("move", 6.5), start("dance", 7.0)]
    events += cycle(["rotate", "flip", "place"], t0=8.0)
    out = manager().feed(30.0, events)
    unexpected = [e for e in out if e.category is C.UNEXPECTED_ACTION]
    assert [(e.observed_action, e.expected_action, e.evidence["reason"]) for e in unexpected] == [
        ("move", "rotate", "out of order"), ("dance", "rotate", "not in recipe")]
    assert out[-1].category is C.PRODUCT_COMPLETED and out[-1].verification is V.DEVIATION


def test_repeats_beyond_the_limit_are_rework():
    events = [start("pick", 0), start("move", 2), start("lid", 4), start("lid", 5),
              start("lid", 6)]
    out = manager(repeats={"lid": 2}).feed(7.0, events)
    rework = [e for e in out if e.category is C.REWORK_DETECTED]
    assert len(rework) == 1 and rework[0].ts == 6 and rework[0].evidence["repeats"] == 3


def test_the_first_step_again_starts_the_next_product():
    events = cycle(["pick", "move", "lid", "rotate"]) + cycle(STEPS, t0=10.0)
    out = manager().feed(40.0, events)
    assert kinds(out) == [
        ("cycle_started", "pick"), ("possible_missing_step", "flip"),
        ("possible_missing_step", "place"), ("product_completed", None),
        ("cycle_started", "pick"), ("product_completed", None)]
    first, second = out[3], out[5]
    assert first.evidence["ended_by"] == "next cycle" and first.verification is V.DEVIATION
    assert second.verification is V.VERIFIED and first.cycle_id != second.cycle_id


def test_a_long_gap_interrupts_an_unfinished_cycle_or_ends_a_finished_one():
    m = manager(timeout_s=30.0)
    assert kinds(m.feed(5.0, cycle(["pick", "move"]))) == [("cycle_started", "pick")]
    assert m.feed(30.0, []) == []  # 26.5 s since move completed at 3.5: still open
    out = m.feed(40.0, [])
    assert [e.category for e in out] == [C.PROCESS_INTERRUPTED]
    assert out[0].ts == 33.5 and out[0].evidence["open"] == ["lid", "rotate", "flip", "place"]

    m = manager(optional=("place",), timeout_s=30.0)
    m.feed(20.0, [start(s, 2.0 * i) for i, s in enumerate(STEPS[:-1])])  # place is optional
    out = m.feed(100.0, [])
    assert [e.category for e in out] == [C.PRODUCT_COMPLETED]
    assert out[0].verification is V.VERIFIED and out[0].evidence["ended_by"] == "timeout"


def test_starting_mid_recipe_reports_the_earlier_steps():
    out = manager().feed(20.0, cycle(["lid", "rotate", "flip", "place"]))
    assert kinds(out)[:3] == [("cycle_started", "lid"), ("possible_missing_step", "pick"),
                              ("possible_missing_step", "move")]


def test_events_of_one_tick_are_taken_in_time_order_and_others_ignored():
    m = manager()
    out = m.feed(5.0, [start("move", 2.0), Event(C.ZONE_ENTERED, 0.5, "cam0"), start("pick", 0.0),
                       Event(C.ACTION_UNCERTAIN, 1.0, "cam0", observed_action="pick")])
    assert kinds(out) == [("cycle_started", "pick")]
    assert m.cycles["cam0"].sequence == ["pick", "move"]


def test_recipe_params_are_checked():
    with pytest.raises(ValidationError, match="at least one step"):
        ProcessParams(steps=[])
    with pytest.raises(ValidationError, match="at least one step"):
        ProcessParams()  # the default is checked too, so graph validation reports it
    with pytest.raises(ValidationError, match="unique"):
        ProcessParams(steps=[{"id": "a"}, {"id": "a"}])
    with pytest.raises(ValidationError):
        ProcessParams(steps=[{"id": "a b"}])
    with pytest.raises(ValueError, match="unique"):
        CycleManager([RecipeStep("a"), RecipeStep("a")], recipe_id="r", timeout_s=1)


def test_the_node_keeps_cycles_across_ticks_and_resets_on_a_restart():
    spec = default_registry.get("logic.process")
    assert spec is not None and spec.every_tick
    params = ProcessParams(steps=[{"id": s} for s in STEPS], name="cyl")
    assert spec.state_factory is not None
    state = spec.state_factory(params)

    def tick(ts: float, events: list[Event]) -> list[Event]:
        ctx = NodeContext("p", ts, ExecutionMode.PREVIEW, Services(), state)
        return spec.handler(ctx, {"events": events}, params)["events"]

    assert kinds(tick(1.0, [start("pick", 0.5)])) == [("cycle_started", "pick")]
    assert tick(2.0, []) == []
    rest = [e for i, s in enumerate(STEPS[1:]) for e in (start(s, 3 + i), done(s, 3.5 + i))]
    assert kinds(tick(10.0, rest))[-1] == ("product_completed", None)
    tick(11.0, [start("pick", 10.5)])
    assert tick(0.5, []) == [] and not state.manager.cycles  # source restarted


def test_each_camera_has_its_own_cycle():
    def on(cam: str, e: Event) -> Event:
        return Event(e.category, e.ts, cam, observed_action=e.observed_action)

    m = CycleManager([RecipeStep("a"), RecipeStep("b")], recipe_id="r", timeout_s=60)
    out = m.feed(10.0, [on("left", start("a", 0)), on("right", start("b", 1)),
                        on("right", done("b", 2))])
    assert [(e.category.value, e.camera_id) for e in out] == [
        ("cycle_started", "left"), ("cycle_started", "right"),
        ("possible_missing_step", "right"), ("product_completed", "right")]
    assert out[-1].verification is V.DEVIATION  # right never did a
    assert set(m.cycles) == {"left"}


def test_rework_counts_only_starts_in_a_row():
    events = [start("pick", 0), start("move", 1), start("dance", 2), start("move", 3)]
    out = manager().feed(4.0, events)
    assert C.REWORK_DETECTED not in [e.category for e in out]  # dance came between


def test_cycle_ids_fit_the_database_column():
    m = CycleManager([RecipeStep("a")], recipe_id="r" * 64, timeout_s=60)
    out = m.feed(1.0, [start("a", 0.0)])
    assert out[0].cycle_id is not None and len(out[0].cycle_id) <= 64


def test_snapshot_shows_where_the_cycle_stands_and_the_last_deviation():
    m = manager()
    assert m.snapshot()["cycles"] == [] and m.snapshot()["next"] == "pick"
    m.feed(5.0, [start("pick", 1.0), start("lid", 3.0)])  # move skipped
    view = m.snapshot()
    [cycle_view] = view["cycles"]
    assert [cycle_view[k] for k in ("current", "done", "missing", "next")] == [
        "lid", ["pick", "lid"], ["move"], "rotate"]
    assert view["last_deviation"]["category"] == "possible_missing_step"
    assert view["last_deviation"]["expected"] == "move"
    m.feed(30.0, cycle(STEPS, t0=20.0))  # pick again: the first product ends, a clean one follows
    view = m.snapshot()
    assert (view["completed"], view["verified"]) == (2, 1)
    assert view["cycles"] == []


def test_the_engine_gives_the_process_view_after_a_tick():
    from app.platform.engine import Engine
    from app.platform.graph import compile_graph, parse_graph

    edge = lambda a, b: {"source": a, "source_port": "events", "target": b,  # noqa: E731
                         "target_port": "events"}
    raw = {"nodes": [
        {"id": "clock", "type": "logic.schedule", "params": {"every_s": 60}},
        {"id": "steps", "type": "logic.step_events", "params": {"steps": [
            {"id": "pick", "start": {"categories": ["scheduled"]}}]}},
        {"id": "recipe", "type": "logic.process",
         "params": {"steps": [{"id": "pick"}, {"id": "fasten"}]}}],
        "edges": [edge("clock", "steps"), edge("steps", "recipe")]}
    engine = Engine(compile_graph(parse_graph(raw), default_registry), Services(),
                    ExecutionMode.PREVIEW)
    assert engine.views()["recipe"]["next"] == "pick"
    engine.tick(1.0)
    [cycle_view] = engine.views()["recipe"]["cycles"]
    assert (cycle_view["current"], cycle_view["next"]) == ("pick", "fasten")
