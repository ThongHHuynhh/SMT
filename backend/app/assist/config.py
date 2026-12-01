"""Assistant settings and saved API keys.

``config.json`` holds the chosen provider and each provider's model and options.
``secrets.json`` holds API keys, each bound to the URL it was saved for; a key is used
only while its provider still points at that URL. The file is created owner-only (0600
on Linux, via mkstemp) and its contents are never returned by the API. Keys can also
come from the usual environment variables. CLI providers (Claude Code, Codex) keep their
own login in ``claude-home`` / ``codex-home`` unless set to use the existing login.
"""

import json
import os
import threading
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, ValidationError, field_validator

from app.core.files import replace_atomic

ProviderName = Literal["local", "anthropic", "openai", "claude_cli", "codex_cli"]
PROVIDERS: tuple[ProviderName, ...] = get_args(ProviderName)
KeySource = Literal["saved", "env", "none"]

TITLES: dict[ProviderName, str] = {
    "local": "Local model",
    "anthropic": "Claude API",
    "openai": "OpenAI API",
    "claude_cli": "Claude subscription",
    "codex_cli": "Codex",
}
KEY_ENV: dict[ProviderName, str] = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}
DEFAULT_LOCAL_URL = "http://127.0.0.1:11434/v1"  # Ollama's OpenAI-compatible endpoint
OPENAI_URL = "https://api.openai.com/v1"
ANTHROPIC_URL = "https://api.anthropic.com"
MAX_KEY_CHARS = 512


class ProviderSettings(BaseModel):
    model: str = Field(default="", max_length=200)
    # Only the local provider's URL can be changed: a stored key is never sent to a
    # URL someone set through the API.
    base_url: str = Field(default="", max_length=500)
    login: Literal["own", "existing"] = "own"
    timeout_s: float = Field(default=180.0, ge=5, le=1800)

    @field_validator("model", "base_url")
    @classmethod
    def _no_control_chars(cls, value: str) -> str:
        if any(ord(ch) < 32 for ch in value):
            raise ValueError("control characters are not allowed")
        return value.strip()


def _defaults() -> dict[ProviderName, ProviderSettings]:
    return {
        "local": ProviderSettings(base_url=DEFAULT_LOCAL_URL),
        "anthropic": ProviderSettings(model="claude-opus-5-5"),
        "openai": ProviderSettings(base_url=OPENAI_URL),
        "claude_cli": ProviderSettings(),
        "codex_cli": ProviderSettings(),
    }


class AssistConfig(BaseModel):
    provider: ProviderName = "local"
    providers: dict[ProviderName, ProviderSettings] = Field(default_factory=_defaults)

    def settings(self, name: ProviderName) -> ProviderSettings:
        return self.providers.get(name) or _defaults()[name]


class ProviderPatch(BaseModel):
    model: str | None = None
    base_url: str | None = None
    login: Literal["own", "existing"] | None = None
    timeout_s: float | None = None
    # Write-only. A string saves the key, "" deletes it, absent keeps it. Its length is
    # checked in AssistStore.update, so a rejected key is never echoed in a 422.
    api_key: str | None = None


class ConfigPatch(BaseModel):
    provider: ProviderName | None = None
    providers: dict[ProviderName, ProviderPatch] = Field(default_factory=dict)


class ConfigError(ValueError):
    pass


class AssistStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @property
    def claude_home(self) -> Path:
        return self.root / "claude-home"

    @property
    def codex_home(self) -> Path:
        return self.root / "codex-home"

    @property
    def drafts_dir(self) -> Path:
        return self.root / "drafts"

    def config(self) -> AssistConfig:
        path = self.root / "config.json"
        if not path.is_file():
            return AssistConfig()
        try:
            stored = AssistConfig.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ConfigError(f"assistant config {path} is unreadable: {exc}") from exc
        return AssistConfig(provider=stored.provider,
                            providers={**_defaults(), **stored.providers})

    def update(self, patch: ConfigPatch) -> AssistConfig:
        with self._lock:
            config = self.config()
            secrets = self._secrets()
            if patch.provider is not None:
                config.provider = patch.provider
            for name, change in patch.providers.items():
                current = config.settings(name)
                values = current.model_dump()
                for field in ("model", "login", "timeout_s"):
                    if getattr(change, field) is not None:
                        values[field] = getattr(change, field)
                if change.base_url is not None:
                    if name != "local":
                        raise ConfigError(f"{TITLES[name]}: the URL cannot be changed")
                    values["base_url"] = change.base_url
                try:
                    config.providers[name] = ProviderSettings.model_validate(values)
                except ValidationError as exc:
                    raise ConfigError(f"{TITLES[name]}: {exc.errors()[0]['msg']}") from exc
                if change.api_key is not None:
                    key = change.api_key.strip()
                    if name in ("claude_cli", "codex_cli"):
                        raise ConfigError(f"{TITLES[name]} uses its own login, not a key")
                    if len(key) > MAX_KEY_CHARS:
                        raise ConfigError(f"the key is longer than {MAX_KEY_CHARS} characters")
                    if any(ord(ch) < 33 or ord(ch) == 127 for ch in key):
                        raise ConfigError("the key holds spaces or control characters")
                    if key:
                        secrets[name] = {"key": key, "url": key_url(name, config)}
                    else:
                        secrets.pop(name, None)
            # Keys are bound to a URL, so the order of these two writes cannot pair a key
            # with a URL it was not saved for, even if one write fails.
            replace_atomic(self.root / "secrets.json", json.dumps(secrets))
            replace_atomic(self.root / "config.json", config.model_dump_json(indent=2))
            return config

    def snapshot(self, name: ProviderName | None = None
                 ) -> tuple[ProviderName, ProviderSettings, str | None]:
        """(provider, its settings, its usable key) read together under the lock."""
        with self._lock:
            config = self.config()
            chosen = name or config.provider
            return chosen, config.settings(chosen), self._key(chosen, config)[0]

    def key(self, name: ProviderName) -> tuple[str | None, KeySource]:
        return self._key(name, self.config())

    def _key(self, name: ProviderName, config: AssistConfig) -> tuple[str | None, KeySource]:
        saved = self._secrets().get(name)
        if saved and saved.get("url") == key_url(name, config):
            return saved["key"], "saved"
        env = KEY_ENV.get(name)
        if env and os.environ.get(env):
            return os.environ[env], "env"
        return None, "none"

    def _secrets(self) -> dict[str, dict[str, str]]:
        path = self.root / "secrets.json"
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"assistant key file {path} is unreadable: {exc}") from exc
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items() if isinstance(v, dict)
                and isinstance(v.get("key"), str) and isinstance(v.get("url"), str)}

    def public(self) -> dict[str, Any]:
        """Config for the UI. Keys appear only as where they come from."""
        with self._lock:
            config = self.config()
            sources = {name: self._key(name, config)[1] for name in PROVIDERS}
        out: dict[str, Any] = {}
        for name in PROVIDERS:
            settings = config.settings(name)
            entry: dict[str, Any] = {"title": TITLES[name], **settings.model_dump()}
            if name in ("claude_cli", "codex_cli"):
                entry.pop("base_url")
            else:
                entry.pop("login")
                entry["key"] = sources[name]
                entry["key_env"] = KEY_ENV.get(name)
            out[name] = entry
        return {"provider": config.provider, "providers": out}


def key_url(name: ProviderName, config: AssistConfig) -> str:
    """The URL a key for ``name`` is sent to: the local server's, or the fixed API's."""
    if name == "local":
        return config.settings("local").base_url.rstrip("/")
    return OPENAI_URL if name == "openai" else ANTHROPIC_URL
