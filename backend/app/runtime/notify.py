"""Alert webhook: POST each new alert of the chosen levels to one URL (``VI_ALERT_WEBHOOK``).

A thread reads alerts raised since the last one sent, oldest first, and posts them one by
one; the tick never waits for it. A failed post (network, 5xx, 429) is tried again with a
growing pause (2 s up to 60 s) and holds back later alerts, so they arrive in order. An
alert the receiver refuses outright (another 4xx) is logged and skipped. The position is
kept in ``<data_dir>/alerts/webhook.json``; the first start begins at that moment, so a
new webhook is not flooded with old alerts. Repeats added to an open alert are not sent.

The body is JSON with every alert field plus ``text`` ("[ALERT] message"), which chat
tools such as Slack's incoming webhooks show as is.
"""

import json
import logging
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from app.core.files import replace_atomic
from app.storage.alerts import AlertStore, Cursor, cursor_of

log = logging.getLogger(__name__)

POLL_S = 2.0
SETTLE_S = 2.0  # alerts younger than this wait a round: a save may still be committing
BACKOFF_S = (2.0, 5.0, 15.0, 30.0, 60.0)
BATCH = 100
TIMEOUT_S = 10.0


def check_webhook_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("VI_ALERT_WEBHOOK must be an http(s) URL")
    return url


def payload(alert: dict[str, Any]) -> dict[str, Any]:
    return {**alert, "text": f"[{alert['level'].upper()}] {alert['message']}"}


class AlertWebhook:
    def __init__(self, url: str, alerts: AlertStore, state_path: Path, *,
                 levels: list[str], client: httpx.Client | None = None) -> None:
        self.url = check_webhook_url(url)
        self.alerts, self.state_path, self.levels = alerts, state_path, levels
        self._client = client or httpx.Client(timeout=TIMEOUT_S)
        self._own_client = client is None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failures = 0
        self.sent = 0
        self.skipped = 0

    @property
    def host(self) -> str:  # for logs: the full URL may hold a secret
        return urlparse(self.url).netloc

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="vi-alert-webhook", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(TIMEOUT_S + 2.0)
            self._thread = None
        if self._own_client:
            self._client.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.run_once()
                wait = POLL_S
            except Exception as exc:  # the loop must survive anything
                wait = BACKOFF_S[min(self._failures, len(BACKOFF_S) - 1)]
                self._failures += 1
                log.warning("alert webhook to %s failed (%s: %s); next try in %.0f s",
                            self.host, type(exc).__name__, exc, wait)
            self._stop.wait(wait)

    def run_once(self, now: datetime | None = None) -> int:
        """Send what is due; returns how many were sent. Raises when a post must be tried
        again (the position stays before that alert)."""
        now = now or datetime.now(UTC)
        cursor = self._cursor(now)
        sent = 0
        for alert in self.alerts.raised(cursor, before=now - timedelta(seconds=SETTLE_S),
                                        limit=BATCH, level=self.levels):
            if self._stop.is_set():
                break
            reply = self._client.post(self.url, json=payload(alert))
            if reply.status_code == 429 or reply.status_code >= 500:
                raise httpx.HTTPStatusError(f"receiver answered {reply.status_code}",
                                            request=reply.request, response=reply)
            if reply.status_code >= 300:
                self.skipped += 1
                log.warning("alert webhook to %s refused alert %s (%s); skipped", self.host,
                            alert["alert_id"], reply.status_code)
            else:
                sent += 1
                self.sent += 1
            self._save(cursor_of(alert, "created_at"))
            self._failures = 0
        return sent

    def _cursor(self, now: datetime) -> Cursor:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return datetime.fromisoformat(data["created_at"]), str(data["alert_id"])
        except FileNotFoundError:
            start = (now, "")  # first start: only alerts from now on
            self._save(start)
            return start
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"cannot read {self.state_path}: {exc}") from exc

    def _save(self, cursor: Cursor) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        replace_atomic(self.state_path, json.dumps(
            {"created_at": cursor[0].isoformat(), "alert_id": cursor[1]}))
