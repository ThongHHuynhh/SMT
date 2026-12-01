"""``vi assist login | test | draft``: the graph drafting assistant from the command line."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from app.assist.config import PROVIDERS, AssistStore
from app.assist.draft import Drafter
from app.assist.prompt import system_prompt_with_examples
from app.assist.providers import (
    ClaudeCliProvider,
    CodexCliProvider,
    Message,
    ProviderError,
    clean_env,
    make_provider,
)
from app.core.settings import Settings
from app.platform.registry import default_registry


def _store(settings: Settings) -> AssistStore:
    return AssistStore(settings.data_dir / "assist")


def cmd_login(args: argparse.Namespace, settings: Settings) -> int:
    """Run the CLI's own sign-in with this app's login folder, so the subscription login
    stays separate from the machine's normal one."""
    store = _store(settings)
    config = store.config()
    if args.tool == "claude":
        provider = ClaudeCliProvider(model="", login="own", home=store.claude_home,
                                     timeout_s=60)
        command = [*provider.executable(), "auth", "login", "--claudeai"]
        env = clean_env("ANTHROPIC_", "CLAUDE")
        env["CLAUDE_CONFIG_DIR"] = str(store.claude_home)
        setting = config.settings("claude_cli")
    else:
        codex = CodexCliProvider(model="", login="own", home=store.codex_home, timeout_s=60)
        command = [*codex.executable(), "login"]
        env = clean_env("CODEX_", "OPENAI_")
        env["CODEX_HOME"] = str(store.codex_home)
        setting = config.settings("codex_cli")
    if setting.login == "existing":
        print("note: the assistant is set to use this machine's existing login; this "
              "signs in to the app's own folder, used when 'login' is 'own'.", file=sys.stderr)
    (store.claude_home if args.tool == "claude" else store.codex_home).mkdir(
        parents=True, exist_ok=True)
    return subprocess.run(command, env=env, check=False).returncode


def cmd_test(args: argparse.Namespace, settings: Settings) -> int:
    provider = make_provider(_store(settings), args.provider)
    try:
        completion = provider.complete("Reply with JSON only.", [Message(
            "user", 'Reply with exactly this JSON and nothing else: {"ok": true}')])
    except ProviderError as exc:
        _print({"ok": False, "provider": provider.name, "error": str(exc)})
        return 1
    _print({"ok": True, "provider": provider.name, "model": completion.model,
            "reply": completion.text[:200], "elapsed_s": round(completion.elapsed_s, 2)})
    return 0


def cmd_draft(args: argparse.Namespace, settings: Settings) -> int:
    from app.main import REPO_ROOT  # same instructions as the server

    store = _store(settings)
    drafter = Drafter(default_registry,
                      system_prompt_with_examples(default_registry, REPO_ROOT / "configs"),
                      store.drafts_dir)
    draft = drafter.draft(args.goal, make_provider(store, args.provider))
    if args.out and draft.graph is not None:
        args.out.write_text(json.dumps(draft.graph, indent=2), encoding="utf-8")
    _print(draft.to_dict())
    return 0 if draft.ok else 1


def _print(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def add_assist_commands(sub: Any) -> None:
    assist = sub.add_parser("assist", help="draft graphs from a written goal with an LLM")
    commands = assist.add_subparsers(dest="assist_command", required=True)

    login = commands.add_parser("login", help="sign in a CLI provider for the assistant")
    login.add_argument("tool", choices=["claude", "codex"])
    login.set_defaults(func=cmd_login)

    test = commands.add_parser("test", help="one tiny call to check a provider answers")
    test.add_argument("--provider", choices=PROVIDERS, default=None)
    test.set_defaults(func=cmd_test)

    draft = commands.add_parser("draft", help="draft a graph for review (never deploys)")
    draft.add_argument("goal")
    draft.add_argument("--provider", choices=PROVIDERS, default=None)
    draft.add_argument("--out", type=Path, default=None, help="write the graph JSON here")
    draft.set_defaults(func=cmd_draft)
