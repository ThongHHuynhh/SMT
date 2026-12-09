"""Live goes first at a shared model: waiting foreground calls before background ones."""
import threading
import time

from app.platform.context import ExecutionMode, Services
from app.platform.engine import Engine
from app.platform.graph import compile_graph, parse_graph
from app.platform.priority import PriorityLock, background_work, is_background
from app.platform.registry import Port, Registry, Stage
from app.platform.types import PortType


def test_a_waiting_foreground_call_goes_before_waiting_background_calls():
    lock = PriorityLock()
    order: list[str] = []
    holding = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with background_work(), lock.hold():
            holding.set()
            release.wait(5)

    def call(name: str, background: bool) -> None:
        with background_work(background), lock.hold():
            order.append(name)

    first = threading.Thread(target=hold)
    first.start()
    assert holding.wait(5)
    editor = threading.Thread(target=call, args=("editor", True))
    editor.start()
    time.sleep(0.1)  # the editor call waits first
    live = threading.Thread(target=call, args=("live", False))
    live.start()
    time.sleep(0.1)
    release.set()
    for t in (first, editor, live):
        t.join(5)
    assert order == ["live", "editor"]


def test_a_preview_engine_runs_its_nodes_as_background_work():
    seen: list[bool] = []
    reg = Registry()

    @reg.node("probe", stage=Stage.INPUT, title="Probe", outputs=(Port("out", PortType.SIGNAL),))
    def probe(ctx, inputs, params):
        seen.append(is_background())
        return {"out": 1.0}

    graph = compile_graph(parse_graph({"schema_version": 1, "nodes": [
        {"id": "p", "type": "probe"}], "edges": []}), reg)
    Engine(graph, Services(), ExecutionMode.PREVIEW).tick(1.0)
    Engine(graph, Services(), ExecutionMode.DEPLOYED).tick(1.0)
    assert seen == [True, False] and not is_background()
