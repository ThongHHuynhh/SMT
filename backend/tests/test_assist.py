"""Graph drafting assistant (G6): settings and keys, providers against fakes, the draft
loop and the API. No real model is called."""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import app.nodes  # noqa: F401 - registers built-in nodes
from app.assist.config import AssistStore, ConfigError, ConfigPatch, ProviderPatch
from app.assist.draft import Drafter, DraftParseError, check_reply, extract_json
from app.assist.prompt import catalogue_lines, strip_schema, system_prompt_with_examples
from app.assist.providers import (
    AnthropicProvider,
    ClaudeCliProvider,
    CodexCliProvider,
    Completion,
    Message,
    OpenAICompatible,
    ProviderError,
    make_provider,
    redact,
)
from app.core.settings import Settings
from app.main import REPO_ROOT, create_app
from app.platform.registry import default_registry

DESK = json.loads((REPO_ROOT / "configs/graphs/desk-station.json").read_text("utf-8"))
METRIC = json.loads((REPO_ROOT / "configs/metrics/cycle-time.json").read_text("utf-8"))


def reply(graph: dict[str, Any] | None = None, **extra: Any) -> str:
    graph = graph if graph is not None else {
        **DESK, "nodes": [{k: v for k, v in n.items() if k != "position"} for n in DESK["nodes"]]}
    return json.dumps({"summary": "Counts placements.", "graph": graph, "metrics": [METRIC],
                       "notes": {"placements": "counts entries into the spot"},
                       "todo": ["check the spot"], **extra})


# --- settings and keys ---

def test_keys_are_saved_write_only_and_never_shown(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    store = AssistStore(tmp_path)
    store.update(ConfigPatch(provider="openai", providers={
        "openai": ProviderPatch(model="gpt-test", api_key="sk-secret-1")}))

    public = json.dumps(store.public())
    assert "sk-secret-1" not in public
    assert store.public()["providers"]["openai"]["key"] == "saved"
    assert "sk-secret-1" not in (tmp_path / "config.json").read_text()
    assert store.key("openai") == ("sk-secret-1", "saved")

    store.update(ConfigPatch(providers={"openai": ProviderPatch(api_key="")}))
    assert store.key("openai") == (None, "none")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert store.key("openai") == ("sk-env", "env")


def test_a_saved_key_never_follows_a_new_url(tmp_path):
    store = AssistStore(tmp_path)
    store.update(ConfigPatch(providers={"local": ProviderPatch(api_key="local-key")}))
    store.update(ConfigPatch(providers={"local": ProviderPatch(model="qwen")}))
    assert store.key("local")[1] == "saved"  # other changes keep it

    store.update(ConfigPatch(providers={"local": ProviderPatch(base_url="http://other:1/v1")}))
    assert store.key("local") == (None, "none")
    assert make_provider(store, "local").api_key is None  # type: ignore[attr-defined]
    store.update(ConfigPatch(providers={"local": ProviderPatch(
        base_url="http://127.0.0.1:11434/v1/")}))
    assert store.key("local")[1] == "saved"  # back at the URL it was saved for
    with pytest.raises(ConfigError, match="URL cannot be changed"):
        store.update(ConfigPatch(providers={"openai": ProviderPatch(base_url="http://x/v1")}))
    with pytest.raises(ConfigError, match="own login"):
        store.update(ConfigPatch(providers={"claude_cli": ProviderPatch(api_key="k")}))
    with pytest.raises(ConfigError, match="spaces"):
        store.update(ConfigPatch(providers={"openai": ProviderPatch(api_key="a b")}))
    with pytest.raises(ConfigError, match="longer"):
        store.update(ConfigPatch(providers={"openai": ProviderPatch(api_key="k" * 600)}))


def test_defaults_local_first_and_claude_model(tmp_path):
    public = AssistStore(tmp_path).public()
    assert public["provider"] == "local"
    assert public["providers"]["local"]["base_url"] == "http://127.0.0.1:11434/v1"
    assert public["providers"]["anthropic"]["model"] == "claude-opus-5-5"
    assert "base_url" not in public["providers"]["claude_cli"]


# --- prompt ---

def test_prompt_lists_every_current_node_and_keeps_fields_named_title():
    prompt = system_prompt_with_examples(default_registry, REPO_ROOT / "configs")
    catalogue = "\n".join(catalogue_lines(default_registry))
    assert catalogue in prompt
    for spec in default_registry:
        listed = f'"type":"{spec.type}"' in catalogue
        # deprecated and hidden nodes are never offered (examples may still show hidden ones)
        assert listed != (spec.deprecated or spec.hidden), spec.type
    assert '"rtmw-balanced"' in prompt  # model choices reach the drafter
    assert '"writes_outside_the_run":true' in prompt
    schema = {"title": "X", "properties": {"title": {"title": "Title", "type": "string"}}}
    assert strip_schema(schema) == {"properties": {"title": {"type": "string"}}}


# --- reply parsing and checks ---

def test_extract_json_skips_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"graph": {"nodes": []}}\n```')["graph"] == {"nodes": []}
    assert "graph" in extract_json('{"a": 1} then {"graph": {}}')
    with pytest.raises(DraftParseError, match="no \"graph\""):
        extract_json('{"a": 1}')
    with pytest.raises(DraftParseError, match="no JSON"):
        extract_json("I cannot help")


def test_check_reply_reports_graph_store_and_metric_problems():
    good = check_reply(json.loads(reply()), default_registry)
    assert good.problems == [] and good.graph is not None and len(good.metrics) == 1

    nodes = [n for n in DESK["nodes"] if n["id"] != "store"] + [
        {"id": "x", "type": "model.nothing"}]
    edges = [e for e in DESK["edges"] if e["target"] != "store"]
    bad = check_reply({"graph": {**DESK, "nodes": nodes, "edges": edges},
                       "metrics": [METRIC, METRIC, {"name": "a b"}]}, default_registry)
    text = "\n".join(bad.problems)
    assert "unknown node type 'model.nothing'" in text
    assert "no result.event_store node" in text
    assert "is used twice" in text and "metric 3" in text


# --- draft loop ---

class Scripted:
    name = "local"

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.calls: list[list[Message]] = []

    def complete(self, system: str, messages: list[Message]) -> Completion:
        self.calls.append(list(messages))
        return Completion(self.texts[len(self.calls) - 1], "fake-model", 0.01)


def drafter(tmp_path: Path) -> Drafter:
    return Drafter(default_registry, "system", tmp_path / "drafts")


def test_problems_go_back_to_the_model_until_the_graph_compiles(tmp_path):
    broken = {**DESK, "nodes": [*DESK["nodes"], {"id": "y", "type": "model.nothing"}]}
    provider = Scripted(["no json here", reply(broken), reply()])

    draft = drafter(tmp_path).draft("count glasses placed in the spot", provider)

    assert draft.ok and draft.rounds == 3 and draft.problems == []
    assert "reply is not usable" in provider.calls[1][-1].content
    assert "unknown node type 'model.nothing'" in provider.calls[2][-1].content
    assert [m.role for m in provider.calls[2]] == ["user", "assistant", "user", "assistant",
                                                   "user"]
    nodes = {n["id"]: n for n in draft.graph["nodes"]}
    assert nodes["placements"]["ui"]["assist_note"] == "counts entries into the spot"
    assert nodes["window"]["position"] == {"x": 0, "y": 0}
    assert nodes["store"]["position"]["x"] > nodes["all"]["position"]["x"]
    assert draft.graph["ui"]["assist"]["draft_id"] == draft.id
    assert "Draw zone 'spot' (node zones) on a camera frame" in draft.todo
    assert any("store" in item for item in draft.review)
    saved = json.loads((tmp_path / "drafts" / f"{draft.id}.json").read_text())
    assert len(saved["replies"]) == 3 and saved["draft"]["ok"] is True


def test_a_draft_that_never_compiles_is_returned_with_its_problems(tmp_path):
    broken = {**DESK, "nodes": [*DESK["nodes"], {"id": "y", "type": "model.nothing"}]}
    draft = drafter(tmp_path).draft("goal", Scripted([reply(broken)] * 3))

    assert not draft.ok and draft.rounds == 3
    assert any("model.nothing" in p for p in draft.problems)
    assert draft.graph is not None  # still opens in the editor for a person to fix


class FailsLater(Scripted):
    def complete(self, system: str, messages: list[Message]) -> Completion:
        if self.calls:
            self.calls.append(list(messages))
            raise ProviderError("Local model: no reply within 5 s")
        return super().complete(system, messages)


def test_a_provider_failure_after_round_one_keeps_the_work(tmp_path):
    broken = {**DESK, "nodes": [*DESK["nodes"], {"id": "y", "type": "model.nothing"}]}
    draft = drafter(tmp_path).draft("goal", FailsLater([reply(broken)]))

    assert not draft.ok and draft.rounds == 1 and "no reply" in draft.error
    assert any("model.nothing" in p for p in draft.problems)
    assert (tmp_path / "drafts" / f"{draft.id}.json").is_file()
    with pytest.raises(ProviderError):
        drafter(tmp_path).draft("goal", _first_fails())


def _first_fails() -> Scripted:
    provider = FailsLater([])
    provider.calls.append([])  # behaves as if a call already happened: the next one fails
    return provider


def test_odd_replies_become_problems_not_crashes(tmp_path):
    zones_bad = {**DESK, "nodes": [{**n, "params": {"zones": 42}} if n["id"] == "zones" else n
                                   for n in DESK["nodes"]]}
    deep = '{"graph": ' + "[" * 100_000 + "]" * 100_000 + "}"
    draft = drafter(tmp_path).draft("goal", Scripted([reply(zones_bad), deep, "x" * 1_000_001]))

    assert not draft.ok and draft.rounds == 3
    assert any("longer than" in p for p in draft.problems)


def test_goal_is_required_and_bounded(tmp_path):
    with pytest.raises(ValueError, match="goal"):
        drafter(tmp_path).draft("   ", Scripted([]))
    with pytest.raises(ValueError, match="longer"):
        drafter(tmp_path).draft("x" * 5000, Scripted([]))


# --- OpenAI-compatible (local and OpenAI API) ---

def chat_ok(content: str, finish: str = "stop") -> dict[str, Any]:
    return {"model": "m1", "choices": [{"message": {"content": content},
                                        "finish_reason": finish}]}


def test_openai_compatible_sends_key_and_json_mode():
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=chat_ok('{"ok": true}'))

    provider = OpenAICompatible("openai", base_url="https://api.test/v1", model="m1",
                                api_key="sk-1", timeout_s=5, transport=httpx.MockTransport(handle))
    completion = provider.complete("sys", [Message("user", "hi")])

    assert completion.text == '{"ok": true}' and completion.model == "m1"
    body = json.loads(seen[0].content)
    assert seen[0].url == "https://api.test/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-1"
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["response_format"] == {"type": "json_object"}


def test_local_server_without_json_mode_is_retried_plainly():
    bodies: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if "response_format" in bodies[-1]:
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        return httpx.Response(200, json=chat_ok("{}"))

    provider = OpenAICompatible("local", base_url="http://127.0.0.1:1/v1", model="q",
                                api_key=None, timeout_s=5, transport=httpx.MockTransport(handle))
    provider.complete("sys", [Message("user", "hi")])
    assert len(bodies) == 2 and "response_format" not in bodies[1]


@pytest.mark.parametrize(("status", "body", "message"), [
    (401, {"error": {"message": "bad key"}}, "key was refused"),
    (404, {}, "not found"),
    (500, {"error": {"message": "boom"}}, "error 500: boom"),
    (200, chat_ok("{", finish="length"), "cut off"),
])
def test_openai_compatible_errors_are_plain(status, body, message):
    transport = httpx.MockTransport(lambda r: httpx.Response(status, json=body))
    provider = OpenAICompatible("local", base_url="http://x/v1", model="q", api_key=None,
                                timeout_s=5, transport=transport)
    with pytest.raises(ProviderError, match=message):
        provider.complete("sys", [Message("user", "hi")])


def test_openai_compatible_redacts_keys_and_limits_size():
    echo = httpx.MockTransport(lambda r: httpx.Response(
        500, json={"error": {"message": f"bad header {r.headers['authorization']}"}}))
    provider = OpenAICompatible("local", base_url="http://x/v1", model="q", api_key="SECRET",
                                timeout_s=5, transport=echo)
    with pytest.raises(ProviderError) as caught:
        provider.complete("s", [Message("user", "hi")])
    assert "SECRET" not in str(caught.value) and "***" in str(caught.value)

    huge = httpx.MockTransport(lambda r: httpx.Response(200, content=b"x" * (5 * 1024 * 1024)))
    with pytest.raises(ProviderError, match="too large"):
        OpenAICompatible("local", base_url="http://x/v1", model="q", api_key=None, timeout_s=5,
                         transport=huge).complete("s", [Message("user", "hi")])
    for content in ({"graph": {}}, False, 0, [], {}):
        odd = httpx.MockTransport(lambda r, c=content: httpx.Response(200, json={
            "choices": [{"message": {"content": c}}]}))
        with pytest.raises(ProviderError, match="unexpected reply format"):
            OpenAICompatible("local", base_url="http://x/v1", model="q", api_key=None,
                             timeout_s=5, transport=odd).complete("s", [Message("user", "hi")])


def test_redaction_keeps_json_usable_and_cuts_after_redacting():
    assert json.loads(redact('{"summary":"Bearer TOKEN-1","graph":{}}', None)) == {
        "summary": "Bearer ***", "graph": {}}
    key = "sk-" + "a" * 400
    echo = httpx.MockTransport(lambda r: httpx.Response(500, json={"error": {
        "message": "x" * 250 + key}}))
    with pytest.raises(ProviderError) as caught:
        OpenAICompatible("local", base_url="http://x/v1", model="q", api_key=key, timeout_s=5,
                         transport=echo).complete("s", [Message("user", "hi")])
    assert "sk-aaa" not in str(caught.value)
    plain = httpx.MockTransport(lambda r: httpx.Response(500, content=(" " * 1990 + key).encode()))
    with pytest.raises(ProviderError) as caught:
        OpenAICompatible("local", base_url="http://x/v1", model="q", api_key=key, timeout_s=5,
                         transport=plain).complete("s", [Message("user", "hi")])
    assert "aaaa" not in str(caught.value)


def test_claude_api_url_is_explicit(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://attacker.invalid")
    assert AnthropicProvider(model="m", api_key="k", timeout_s=5).base_url ==         "https://api.anthropic.com"


def test_openai_compatible_needs_a_model_server_and_key():
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    local = OpenAICompatible("local", base_url="http://127.0.0.1:1/v1", model="q",
                             api_key=None, timeout_s=5, transport=httpx.MockTransport(refuse))
    with pytest.raises(ProviderError, match="Is the model server running"):
        local.complete("s", [Message("user", "hi")])
    with pytest.raises(ProviderError, match="set a model"):
        OpenAICompatible("local", base_url="x", model="", api_key=None,
                         timeout_s=5).complete("s", [])
    with pytest.raises(ProviderError, match="no API key"):
        OpenAICompatible("openai", base_url="x", model="m", api_key=None,
                         timeout_s=5).complete("s", [])


# --- Claude API, against a fake HTTP server ---

class FakeApi:
    def __init__(self, status: int, body: dict[str, Any]) -> None:
        self.status, self.body = status, body
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("content-length", 0))
                headers = {k.lower(): v for k, v in self.headers.items()}
                api.requests.append((headers, json.loads(self.rfile.read(length))))
                data = json.dumps(api.body).encode()
                self.send_response(api.status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self) -> None:
        self.server.shutdown()


def message(stop: str = "end_turn", text: str = '{"ok": true}', **extra: Any) -> dict[str, Any]:
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": text}], "stop_reason": stop,
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}, **extra}


def test_claude_api_sends_key_and_refusal_fallbacks():
    api = FakeApi(200, message())
    try:
        provider = AnthropicProvider(model="claude-opus-5-5", api_key="sk-ant-1", timeout_s=10,
                                     base_url=api.url)
        completion = provider.complete("sys", [Message("user", "hi")])
        AnthropicProvider(model="claude-haiku-5-5", api_key="sk-ant-1", timeout_s=10,
                          base_url=api.url).complete("sys", [Message("user", "hi")])
    finally:
        api.close()
    assert completion.text == '{"ok": true}'
    headers, body = api.requests[0]
    assert "sk-ant-1" in (headers.get("x-api-key", ""), headers.get("authorization", "")[7:])
    assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
    assert body["fallbacks"] == "default" and body["system"] == "sys"
    assert body["max_tokens"] == 16000
    plain_headers, plain_body = api.requests[1]
    assert "fallbacks" not in plain_body and "anthropic-beta" not in plain_headers


@pytest.mark.parametrize(("status", "body", "match"), [
    (200, message(stop="refusal", stop_details={"type": "refusal", "category": "cyber",
                                                "explanation": None}), "declined \\(cyber\\)"),
    (200, message(stop="max_tokens"), "cut off"),
    (401, {"type": "error", "error": {"type": "authentication_error", "message": "x"}},
     "key was refused"),
    (404, {"type": "error", "error": {"type": "not_found_error", "message": "x"}}, "not found"),
])
def test_claude_api_errors_are_plain(status, body, match):
    api = FakeApi(status, body)
    try:
        with pytest.raises(ProviderError, match=match):
            AnthropicProvider(model="claude-opus-5-5", api_key="k", timeout_s=10,
                              base_url=api.url).complete("s", [Message("user", "hi")])
    finally:
        api.close()


# --- CLI providers, against fake binaries ---

FAKE_CLI = r'''
import json, os, sys
args = sys.argv[1:]
prompt = sys.stdin.read()
record = {"args": args, "prompt": prompt, "env": {k: os.environ.get(k) for k in (
    "CLAUDE_CONFIG_DIR", "ANTHROPIC_API_KEY", "CLAUDE_CODE_X", "CODEX_HOME", "OPENAI_API_KEY")}}
with open(os.environ["FAKE_RECORD"], "w", encoding="utf-8") as f:
    json.dump(record, f)
mode = os.environ.get("FAKE_MODE", "ok")
reply = os.environ.get("FAKE_REPLY", '{"ok": true}')
if mode == "huge":
    sys.stdout.write("x" * (5 * 1024 * 1024)); sys.stdout.flush()
if mode == "slow":
    import time; time.sleep(30)
if mode == "child":  # a launcher whose real work runs in a child process
    import subprocess, time
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with open(os.environ["FAKE_RECORD"] + ".pid", "w") as f:
        f.write(str(child.pid))
    time.sleep(30)
if "exec" in args:  # codex
    if mode == "fail":
        print("ERROR: 401 Unauthorized", file=sys.stderr); sys.exit(1)
    with open(args[args.index("-o") + 1], "w", encoding="utf-8") as f:
        f.write(reply)
else:  # claude
    if mode == "fail":
        print(json.dumps({"type": "result", "is_error": True, "result": "Not logged in"}))
        sys.exit(1)
    print(json.dumps({"type": "result", "is_error": False, "result": reply,
                      "modelUsage": {"claude-opus-5-5": {}}}))
'''


@pytest.fixture
def fake_cli(tmp_path, monkeypatch):
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI, encoding="utf-8")
    record = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_RECORD", str(record))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-pass")
    monkeypatch.setenv("CLAUDE_CODE_X", "must-not-pass")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-pass")
    return [sys.executable, str(script)], record


def test_claude_cli_strips_api_keys_and_uses_its_own_login(tmp_path, fake_cli):
    command, record = fake_cli
    provider = ClaudeCliProvider(model="opus", login="own", home=tmp_path / "home",
                                 timeout_s=30, command=command)
    completion = provider.complete("SYSTEM", [Message("user", "goal"),
                                              Message("assistant", "draft"),
                                              Message("user", "fix")])
    seen = json.loads(record.read_text())
    assert completion.text == '{"ok": true}' and completion.model == "claude-opus-5-5"
    assert seen["env"] == {"CLAUDE_CONFIG_DIR": str(tmp_path / "home"), "ANTHROPIC_API_KEY": None,
                           "CLAUDE_CODE_X": None, "CODEX_HOME": None,
                           "OPENAI_API_KEY": "must-not-pass"}
    assert seen["args"][seen["args"].index("--tools"):][:2] == ["--tools", ""]
    assert seen["args"][-2:] == ["--model", "opus"]
    assert seen["prompt"].startswith("SYSTEM") and "=== Your earlier reply ===" in seen["prompt"]


def test_claude_cli_existing_login_and_errors(tmp_path, fake_cli, monkeypatch):
    command, record = fake_cli
    provider = ClaudeCliProvider(model="", login="existing", home=tmp_path / "home",
                                 timeout_s=30, command=command)
    provider.complete("s", [Message("user", "g")])
    assert json.loads(record.read_text())["env"]["CLAUDE_CONFIG_DIR"] is None
    monkeypatch.setenv("FAKE_MODE", "fail")
    with pytest.raises(ProviderError, match="Not logged in. Log in with: uv run vi assist login"):
        provider.complete("s", [Message("user", "g")])


def test_codex_cli_reads_the_last_message_file(tmp_path, fake_cli, monkeypatch):
    command, record = fake_cli
    provider = CodexCliProvider(model="", login="own", home=tmp_path / "chome", timeout_s=30,
                                command=command)
    assert provider.complete("s", [Message("user", "g")]).text == '{"ok": true}'
    seen = json.loads(record.read_text())
    assert seen["env"]["CODEX_HOME"] == str(tmp_path / "chome")
    assert seen["env"]["OPENAI_API_KEY"] is None
    assert {"-s", "read-only", "--ephemeral", "--skip-git-repo-check"} <= set(seen["args"])
    assert seen["args"][seen["args"].index("shell_tool") - 1] == "--disable"
    monkeypatch.setenv("FAKE_MODE", "fail")
    with pytest.raises(ProviderError, match="401.*vi assist login codex"):
        provider.complete("s", [Message("user", "g")])


@pytest.mark.parametrize(("mode", "match"), [("huge", "too large"), ("slow", "no reply within")])
def test_cli_output_and_time_are_bounded(tmp_path, fake_cli, monkeypatch, mode, match):
    command, _ = fake_cli
    monkeypatch.setenv("FAKE_MODE", mode)
    provider = ClaudeCliProvider(model="", login="own", home=tmp_path / "h", timeout_s=3,
                                 command=command)
    with pytest.raises(ProviderError, match=match):
        provider.complete("s", [Message("user", "g")])


def test_cli_timeout_stops_the_whole_process_tree(tmp_path, fake_cli, monkeypatch):
    command, record = fake_cli
    monkeypatch.setenv("FAKE_MODE", "child")
    provider = ClaudeCliProvider(model="", login="own", home=tmp_path / "h", timeout_s=4,
                                 command=command)
    with pytest.raises(ProviderError, match="no reply within"):
        provider.complete("s", [Message("user", "g")])
    pid = int(Path(str(record) + ".pid").read_text())
    assert not _alive(pid)


def _alive(pid: int) -> bool:
    import os
    import subprocess
    if sys.platform == "win32":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                             text=True, check=False).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_missing_cli_is_a_plain_error(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    with pytest.raises(ProviderError, match="`claude` command was not found"):
        ClaudeCliProvider(model="", login="own", home=tmp_path, timeout_s=5).complete("s", [])


def test_make_provider_follows_the_saved_choice(tmp_path):
    store = AssistStore(tmp_path)
    assert make_provider(store).name == "local"
    store.update(ConfigPatch(provider="codex_cli"))
    assert isinstance(make_provider(store), CodexCliProvider)
    assert isinstance(make_provider(store, "anthropic"), AnthropicProvider)


# --- API ---

@pytest.fixture
def client(tmp_path, fake_cli, monkeypatch):
    command, _ = fake_cli
    monkeypatch.setenv("FAKE_REPLY", reply())
    api = create_app(Settings(data_dir=tmp_path / "data"))
    api.state.assist_overrides = {"commands": {"claude_cli": command}}
    with TestClient(api) as test_client:
        yield test_client


def test_api_drafts_with_the_chosen_provider(client):
    config = client.put("/v1/assist/config", json={
        "provider": "claude_cli", "providers": {"openai": {"api_key": "sk-hidden"}}})
    assert config.status_code == 200
    assert "sk-hidden" not in config.text
    assert config.json()["providers"]["openai"]["key"] == "saved"

    draft = client.post("/v1/assist/draft", json={"goal": "count glasses put in the spot"})
    assert draft.status_code == 200, draft.text
    body = draft.json()
    assert body["ok"] and body["provider"] == "claude_cli" and body["rounds"] == 1
    assert body["metrics"][0]["name"] == "cycle-time"
    stored = client.get(f"/v1/assist/drafts/{body['id']}")
    assert stored.status_code == 200 and stored.json()["draft"]["id"] == body["id"]
    assert client.get("/v1/assist/drafts/..%2Fsecrets").status_code == 404


def test_api_test_call_and_errors(client, monkeypatch):
    client.put("/v1/assist/config", json={"provider": "claude_cli"})
    assert client.post("/v1/assist/test", json={}).json()["ok"] is True
    monkeypatch.setenv("FAKE_MODE", "fail")
    failed = client.post("/v1/assist/test", json={}).json()
    assert failed["ok"] is False and "Not logged in" in failed["error"]
    assert client.post("/v1/assist/draft", json={"goal": "g"}).status_code == 502
    assert client.post("/v1/assist/draft", json={"goal": ""}).status_code == 422
    bad = client.put("/v1/assist/config", json={"providers": {"openai": {"base_url": "http://x"}}})
    assert bad.status_code == 422
    assert client.put("/v1/assist/config", json={"provider": "nope"}).status_code == 422
    for body in ({"providers": {"openai": "sk-echo-1"}},
                 {"providers": {"openai": {"api_key": "sk-echo-1" * 100}}}):
        refused = client.put("/v1/assist/config", json=body)
        assert refused.status_code == 422 and "sk-echo-1" not in refused.text
