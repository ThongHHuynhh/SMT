"""LLM providers behind one call: ``complete(system, messages) -> Completion``.

- ``local``: any OpenAI-compatible server on this machine (Ollama, LM Studio, llama.cpp).
- ``openai``: the OpenAI API with an API key (same wire format as local).
- ``anthropic``: the Claude API through the official SDK.
- ``claude_cli``: a Claude subscription through the unmodified ``claude -p`` binary. Its
  login lives in its own config dir; every ANTHROPIC_* / CLAUDE_* variable is removed so
  an API key in the environment cannot replace the subscription login.
- ``codex_cli``: a ChatGPT/Codex login through ``codex exec`` in an empty folder with a
  read-only sandbox and its shell, browser, apps and plugins switched off.

Errors are ``ProviderError`` with a message fit for the UI. A key is removed from every
error and reply text before it leaves the provider. Replies are size-limited.
"""

import base64
import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import anthropic
import httpx

from app.assist.config import ANTHROPIC_URL, OPENAI_URL, TITLES, AssistStore, ProviderName

Role = Literal["user", "assistant"]
MAX_TOKENS = 16000
# Models that take server-side refusal fallbacks (beta); others run without.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
                   "claude-sonnet-5-5"}
CLI_SYSTEM = "You turn written monitoring goals into graph JSON. Reply with JSON only."
MAX_REPLY_BYTES = 4 * 1024 * 1024
# Codex features that let the agent act or read beyond the prompt; drafting needs none.
CODEX_OFF = ("shell_tool", "code_mode_host", "apps", "plugins", "browser_use",
             "browser_use_external", "computer_use", "image_generation", "hooks",
             "multi_agent")


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str
    images: tuple[bytes, ...] = ()  # JPEG pictures; only the OpenAI-compatible providers send them


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    model: str
    elapsed_s: float


class ProviderError(RuntimeError):
    pass


class Provider(Protocol):
    name: ProviderName

    def complete(self, system: str, messages: list[Message]) -> Completion: ...


class OpenAICompatible:
    """POST {base_url}/chat/completions with an optional bearer key."""

    def __init__(self, name: ProviderName, *, base_url: str, model: str, api_key: str | None,
                 timeout_s: float, transport: httpx.BaseTransport | None = None) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.transport = transport

    def complete(self, system: str, messages: list[Message], *, json_mode: bool = True,
                 max_tokens: int | None = None) -> Completion:
        """``json_mode`` asks for a JSON reply (graph drafts); off for plain answers.
        Messages with ``images`` send them as base64 JPEG data URLs."""
        title = TITLES[self.name]
        if not self.model:
            raise ProviderError(f"{title}: set a model name first")
        if self.name == "openai" and not self.api_key:
            raise ProviderError(f"{title}: no API key (save one, or set OPENAI_API_KEY)")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [*([{"role": "system", "content": system}] if system else []),
                         *({"role": m.role, "content": _content(m)} for m in messages)],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        started = time.monotonic()
        with httpx.Client(timeout=self.timeout_s, transport=self.transport) as client:
            status, raw = self._post(client, body, headers)
            if status == 400 and b"response_format" in raw and "response_format" in body:
                body.pop("response_format")  # some local servers lack JSON mode
                status, raw = self._post(client, body, headers)
        if status in (401, 403):
            raise ProviderError(f"{title}: the key was refused ({status})")
        if status == 404:
            raise ProviderError(f"{title}: model {self.model!r} or the endpoint was not found")
        if status >= 400:
            detail = _short(redact(_error_text(raw), self.api_key))
            raise ProviderError(f"{title}: error {status}: {detail}")
        try:
            data = json.loads(raw)
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, RecursionError) as exc:
            raise ProviderError(f"{title}: unexpected reply format") from exc
        text = "" if text is None else text
        if not isinstance(text, str):
            raise ProviderError(f"{title}: unexpected reply format")
        if choice.get("finish_reason") == "length":
            raise ProviderError(f"{title}: the reply was cut off (model output limit)")
        return Completion(redact(text, self.api_key),
                          redact(str(data.get("model") or self.model), self.api_key),
                          time.monotonic() - started)

    def _post(self, client: httpx.Client, body: dict[str, Any],
              headers: dict[str, str]) -> tuple[int, bytes]:
        """(status, body) with the body read up to MAX_REPLY_BYTES. ``timeout_s`` bounds
        each read; the whole reply must also arrive within about twice that."""
        title = TITLES[self.name]
        deadline = time.monotonic() + self.timeout_s
        try:
            with client.stream("POST", f"{self.base_url}/chat/completions", json=body,
                               headers=headers) as response:
                chunks, size = [], 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > MAX_REPLY_BYTES:
                        raise ProviderError(f"{title}: the reply is too large")
                    if time.monotonic() > deadline:
                        raise ProviderError(f"{title}: no reply within {self.timeout_s:.0f} s")
                    chunks.append(chunk)
                return response.status_code, b"".join(chunks)
        except httpx.TimeoutException as exc:
            raise ProviderError(f"{title}: no reply within {self.timeout_s:.0f} s") from exc
        except httpx.HTTPError as exc:
            hint = " Is the model server running?" if self.name == "local" else ""
            raise ProviderError(f"{title}: cannot reach {self.base_url}.{hint}") from exc


class AnthropicProvider:
    name: ProviderName = "anthropic"

    def __init__(self, *, model: str, api_key: str | None, timeout_s: float,
                 base_url: str | None = None) -> None:
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        # Always explicit, so ANTHROPIC_BASE_URL in the environment never redirects a key.
        self.base_url = base_url or ANTHROPIC_URL

    def complete(self, system: str, messages: list[Message]) -> Completion:
        if not self.model:
            raise ProviderError("Claude API: set a model name first")
        no_images("Claude API", messages)
        started = time.monotonic()
        # The reply size is bounded by MAX_TOKENS on Anthropic's own endpoint.
        try:
            # No saved key: the SDK reads ANTHROPIC_API_KEY or an `ant auth login` profile.
            with anthropic.Anthropic(api_key=self.api_key, base_url=self.base_url,
                                     timeout=self.timeout_s, max_retries=2) as client:
                response = self._create(client, system, messages)
        except anthropic.AuthenticationError as exc:
            raise ProviderError("Claude API: the key was refused") from exc
        except anthropic.PermissionDeniedError as exc:
            raise ProviderError("Claude API: this key may not use that model") from exc
        except anthropic.NotFoundError as exc:
            raise ProviderError(f"Claude API: model {self.model!r} not found") from exc
        except anthropic.RateLimitError as exc:
            raise ProviderError("Claude API: rate limited; try again shortly") from exc
        except anthropic.APIStatusError as exc:
            detail = _short(redact(str(exc.message), self.api_key))
            raise ProviderError(f"Claude API: error {exc.status_code}: {detail}") from exc
        except anthropic.APITimeoutError as exc:
            raise ProviderError(f"Claude API: no reply within {self.timeout_s:.0f} s") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError("Claude API: cannot reach the API") from exc
        except anthropic.AnthropicError as exc:  # e.g. no credentials at all
            raise ProviderError(f"Claude API: {_short(redact(str(exc), self.api_key))}") from exc
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise ProviderError(f"Claude API: declined ({category or 'no category'})")
        if response.stop_reason == "max_tokens":
            raise ProviderError("Claude API: the reply was cut off (output limit)")
        try:
            text = "".join(block.text for block in response.content if block.type == "text")
        except (AttributeError, TypeError) as exc:
            raise ProviderError("Claude API: unexpected reply format") from exc
        return Completion(redact(text, self.api_key), str(response.model),
                          time.monotonic() - started)

    def _create(self, client: anthropic.Anthropic, system: str, messages: list[Message]) -> Any:
        payload: list[Any] = [{"role": m.role, "content": m.content} for m in messages]
        if self.model in FALLBACK_MODELS:
            # On a policy decline the API re-runs the request on a fallback model.
            return client.beta.messages.create(
                model=self.model, max_tokens=MAX_TOKENS, system=system, messages=payload,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return client.messages.create(model=self.model, max_tokens=MAX_TOKENS, system=system,
                                      messages=payload)


def _content(message: Message) -> str | list[dict[str, Any]]:
    if not message.images:
        return message.content
    return [{"type": "text", "text": message.content},
            *({"type": "image_url",
               "image_url": {"url": "data:image/jpeg;base64,"
                                    + base64.b64encode(image).decode("ascii")}}
              for image in message.images)]


def no_images(title: str, messages: list[Message]) -> None:
    if any(m.images for m in messages):
        raise ProviderError(f"{title}: pictures are only sent to OpenAI-compatible servers")


def flatten(system: str, messages: list[Message]) -> str:
    """One prompt for single-shot CLIs: instructions, then the conversation so far."""
    no_images("this provider", messages)
    parts = [system]
    for message in messages:
        label = "Your earlier reply" if message.role == "assistant" else "Request"
        parts.append(f"=== {label} ===\n{message.content}")
    return "\n\n".join(parts)


def clean_env(*prefixes: str) -> dict[str, str]:
    return {k: v for k, v in os.environ.items()
            if not any(k.upper().startswith(p) for p in prefixes)}


class CliProvider:
    """Shared subprocess handling for the Claude Code and Codex CLIs."""

    name: ProviderName
    binary: str
    login_hint: str

    def __init__(self, *, model: str, login: str, home: Path, timeout_s: float,
                 command: list[str] | None = None) -> None:
        self.model = model
        self.login = login
        self.home = home
        self.timeout_s = timeout_s
        self.command = command

    def executable(self) -> list[str]:
        if self.command:
            return list(self.command)
        found = shutil.which(self.binary)
        if not found:
            raise ProviderError(f"{TITLES[self.name]}: the `{self.binary}` command was not "
                                f"found on this machine")
        return [found]

    def run(self, args: list[str], prompt: str, env: dict[str, str], cwd: str,
            watch: Path | None = None) -> tuple[int, str, str]:
        """(exit code, stdout, stderr). Output goes to files in ``cwd`` and the process is
        stopped when it runs past the timeout or writes more than MAX_REPLY_BYTES (to
        stdout, stderr or ``watch``)."""
        title = TITLES[self.name]
        out_path, err_path, in_path = (Path(cwd) / n for n in ("stdout", "stderr", "stdin"))
        in_path.write_text(prompt, encoding="utf-8")
        watched = [out_path, err_path, *([watch] if watch else [])]
        with in_path.open("rb") as stdin, out_path.open("wb") as stdout, \
                err_path.open("wb") as stderr:
            try:
                process = subprocess.Popen(args, stdin=stdin, stdout=stdout, stderr=stderr,
                                           cwd=cwd, env=env,
                                           start_new_session=sys.platform != "win32")
            except OSError as exc:
                raise ProviderError(f"{title}: could not start `{self.binary}`: {exc}") from exc
            deadline = time.monotonic() + self.timeout_s
            try:
                while process.poll() is None:
                    if time.monotonic() > deadline:
                        raise ProviderError(f"{title}: no reply within {self.timeout_s:.0f} s")
                    if any(_size(p) > MAX_REPLY_BYTES for p in watched):
                        raise ProviderError(f"{title}: the reply is too large")
                    time.sleep(0.1)
            finally:
                _kill_tree(process)  # also when the CLI exited but left children running
        if any(_size(p) > MAX_REPLY_BYTES for p in watched):
            raise ProviderError(f"{title}: the reply is too large")
        return process.returncode, _read(out_path), _read(err_path)

    def failure(self, detail: str) -> ProviderError:
        text = _short(redact(detail.strip() or "no output", None))
        lowered = text.lower()
        if any(word in lowered for word in ("login", "log in", "logged in", "401",
                                            "unauthorized", "authenticat")):
            text += f". Log in with: {self.login_hint}"
        return ProviderError(f"{TITLES[self.name]}: {text}")


class ClaudeCliProvider(CliProvider):
    name: ProviderName = "claude_cli"
    binary = "claude"
    login_hint = "uv run vi assist login claude"

    def complete(self, system: str, messages: list[Message]) -> Completion:
        args = [*self.executable(), "-p", "--output-format", "json", "--tools", "",
                "--strict-mcp-config", "--setting-sources", "project",
                "--no-session-persistence", "--system-prompt", CLI_SYSTEM]
        if self.model:
            args += ["--model", self.model]
        env = clean_env("ANTHROPIC_", "CLAUDE")
        if self.login == "own":
            self.home.mkdir(parents=True, exist_ok=True)
            env["CLAUDE_CONFIG_DIR"] = str(self.home)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="vi-assist-", ignore_cleanup_errors=True) as cwd:
            code, stdout, stderr = self.run(args, flatten(system, messages), env, cwd)
        try:
            result = json.loads(stdout)
        except (ValueError, RecursionError):
            raise self.failure(stderr or stdout) from None
        if not isinstance(result, dict):
            raise self.failure(stdout)
        if result.get("is_error") or code != 0:
            raise self.failure(str(result.get("result") or stderr or "failed"))
        text = result.get("result")
        if not isinstance(text, str):
            raise self.failure("no result in the reply")
        model = self.model or "default"
        usage = result.get("modelUsage")
        if isinstance(usage, dict) and usage:
            model = next(iter(usage))
        return Completion(redact(text, None), model, time.monotonic() - started)


class CodexCliProvider(CliProvider):
    name: ProviderName = "codex_cli"
    binary = "codex"
    login_hint = "uv run vi assist login codex"

    def complete(self, system: str, messages: list[Message]) -> Completion:
        env = clean_env("CODEX_", "OPENAI_")
        if self.login == "own":
            self.home.mkdir(parents=True, exist_ok=True)
            env["CODEX_HOME"] = str(self.home)
        started = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="vi-assist-", ignore_cleanup_errors=True) as cwd:
            out = Path(cwd) / "reply.txt"
            work = Path(cwd) / "work"
            work.mkdir()
            args = [*self.executable(), "exec", "--skip-git-repo-check", "--ephemeral",
                    "--ignore-user-config", "--ignore-rules", "-s", "read-only",
                    "--color", "never", "-C", str(work), "-o", str(out)]
            for feature in CODEX_OFF:
                args += ["--disable", feature]
            if self.model:
                args += ["-m", self.model]
            args.append("-")
            code, stdout, stderr = self.run(args, flatten(system, messages), env, cwd,
                                            watch=out)
            text = _read(out) if out.is_file() else ""
        if code != 0 or not text.strip():
            raise self.failure(_tail(stderr) or stdout)
        return Completion(redact(text, None), self.model or "default",
                          time.monotonic() - started)


def make_provider(store: AssistStore, name: ProviderName | None = None, *,
                  commands: dict[str, list[str]] | None = None,
                  urls: dict[str, str] | None = None) -> Provider:
    """Build the named (or chosen) provider from saved settings.

    ``commands`` and ``urls`` replace CLI paths and API URLs; tests use them. They are
    never taken from the HTTP API.
    """
    name, settings, key = store.snapshot(name)
    commands, urls = commands or {}, urls or {}
    if name in ("local", "openai"):
        base = settings.base_url if name == "local" else urls.get("openai", OPENAI_URL)
        return OpenAICompatible(name, base_url=base, model=settings.model, api_key=key,
                                timeout_s=settings.timeout_s)
    if name == "anthropic":
        return AnthropicProvider(model=settings.model, api_key=key,
                                 timeout_s=settings.timeout_s, base_url=urls.get("anthropic"))
    if name == "claude_cli":
        return ClaudeCliProvider(model=settings.model, login=settings.login,
                                 home=store.claude_home, timeout_s=settings.timeout_s,
                                 command=commands.get("claude_cli"))
    return CodexCliProvider(model=settings.model, login=settings.login, home=store.codex_home,
                            timeout_s=settings.timeout_s, command=commands.get("codex_cli"))


def redact(text: str, secret: str | None) -> str:
    """``text`` with ``secret`` and anything sent as a bearer token blanked out."""
    if secret:
        text = text.replace(secret, "***")
    return re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+", r"\1***", text)


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop the CLI and everything it started, before its temp folder is removed. On
    POSIX the whole process group goes, even after the CLI itself exited. On Windows the
    tree is found from the CLI's process, so a child that outlives the CLI is not reached
    (a Job Object would be; not done yet)."""
    if sys.platform == "win32":
        if process.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                           capture_output=True, check=False)
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    if process.poll() is None:
        process.kill()
    process.wait()


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _read(path: Path) -> str:
    with path.open("rb") as handle:
        return handle.read(MAX_REPLY_BYTES).decode("utf-8", errors="replace")


def _error_text(raw: bytes) -> str:
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return raw.decode("utf-8", errors="replace")  # redacted, then cut, by the caller
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error or data)


def _short(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tail(text: str, lines: int = 6) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])
