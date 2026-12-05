"""Job queue (F8): work items handed from the API to a worker, in process or through SQS.

Both adapters behave like SQS: a received message is hidden for ``visibility_s``
seconds; the worker acks it when done. A worker that dies without acking loses
nothing: the message shows again after the timeout (``receives`` counts deliveries,
so a worker can give up on a message that keeps failing). ``release`` shows it again
at once. Delivery is at least once: a job must be safe to run twice.

SQS needs the ``aws`` extra (``uv sync --extra aws``).
"""

import itertools
import json
import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

from app.core.settings import Settings

MAX_WAIT_S = 20.0  # SQS long polling waits at most 20 s
MAX_VISIBILITY_S = 43200  # SQS limit: 12 hours


@dataclass(frozen=True, slots=True)
class Message:
    id: str
    body: dict[str, Any]
    receipt: str  # this delivery; ack and release need it
    receives: int  # deliveries so far, this one included


class JobQueue(Protocol):
    def send(self, body: dict[str, Any]) -> str:
        """Queue a JSON object; returns the message id."""

    def receive(self, wait_s: float = 0.0, visibility_s: float = 300.0) -> Message | None:
        """The next message, hidden from others for ``visibility_s``; None after ``wait_s``
        (at most 20 s) without one."""

    def ack(self, message: Message) -> None:
        """Done: remove the message. A delivery that timed out and was received again
        may no longer be acked with its old receipt (the newer delivery owns it)."""

    def release(self, message: Message) -> None:
        """Not done: show the message to workers again now."""

    def extend(self, message: Message, visibility_s: float) -> None:
        """Still working: hide the message for ``visibility_s`` more seconds from now. Raises
        LookupError when this delivery no longer owns the message (it timed out)."""


def _check(wait_s: float, visibility_s: float) -> None:
    if not 0 <= wait_s <= MAX_WAIT_S:
        raise ValueError(f"wait_s must be 0-{MAX_WAIT_S:g}")
    if not 0 < visibility_s <= MAX_VISIBILITY_S:
        raise ValueError(f"visibility_s must be above 0 and at most {MAX_VISIBILITY_S}")


@dataclass(slots=True)
class _Item:
    id: str
    body: str
    receives: int = 0
    receipt: str = ""
    hidden_until: float = 0.0


class MemoryQueue:
    """In-process queue for ``VI_ROLE=all`` and tests; lost when the process ends."""

    def __init__(self) -> None:
        self._ready: deque[_Item] = deque()
        self._inflight: dict[str, _Item] = {}  # receipt -> item
        self._cond = threading.Condition()
        self._receipts = itertools.count(1)

    def send(self, body: dict[str, Any]) -> str:
        item = _Item(uuid.uuid4().hex, json.dumps(body))  # a copy, and JSON like SQS
        with self._cond:
            self._ready.append(item)
            self._cond.notify()
        return item.id

    def _reclaim(self, now: float) -> float | None:
        """Show timed-out deliveries again; returns when the next one times out."""
        soonest = None
        for receipt, item in list(self._inflight.items()):
            if item.hidden_until <= now:
                del self._inflight[receipt]
                self._ready.append(item)
            elif soonest is None or item.hidden_until < soonest:
                soonest = item.hidden_until
        return soonest

    def receive(self, wait_s: float = 0.0, visibility_s: float = 300.0) -> Message | None:
        _check(wait_s, visibility_s)
        deadline = time.monotonic() + wait_s
        with self._cond:
            while True:
                now = time.monotonic()
                soonest = self._reclaim(now)
                if self._ready:
                    item = self._ready.popleft()
                    item.receives += 1
                    item.receipt = f"{item.id}:{next(self._receipts)}"
                    item.hidden_until = now + visibility_s
                    self._inflight[item.receipt] = item
                    self._cond.notify_all()  # other waiters: a new deadline to wake for
                    return Message(item.id, json.loads(item.body), item.receipt, item.receives)
                if now >= deadline:
                    return None
                until = deadline if soonest is None else min(deadline, soonest)
                self._cond.wait(max(0.0, until - now))

    def ack(self, message: Message) -> None:
        with self._cond:
            self._inflight.pop(message.receipt, None)

    def release(self, message: Message) -> None:
        with self._cond:
            item = self._inflight.pop(message.receipt, None)
            if item is not None:
                self._ready.appendleft(item)
                self._cond.notify()

    def extend(self, message: Message, visibility_s: float) -> None:
        _check(0.0, visibility_s)
        with self._cond:
            now = time.monotonic()
            item = self._inflight.get(message.receipt)
            if item is None or item.hidden_until <= now:
                raise LookupError(f"message {message.id} timed out; another worker may have it")
            item.hidden_until = now + visibility_s
            self._cond.notify_all()


class SqsQueue:
    def __init__(self, url: str, *, client: Any) -> None:
        if not url:
            raise ValueError("the SQS queue needs a URL (VI_SQS_QUEUE_URL)")
        self.url = url
        self.client = client

    def send(self, body: dict[str, Any]) -> str:
        response = self.client.send_message(QueueUrl=self.url, MessageBody=json.dumps(body))
        return str(response["MessageId"])

    def receive(self, wait_s: float = 0.0, visibility_s: float = 300.0) -> Message | None:
        _check(wait_s, visibility_s)
        response = self.client.receive_message(
            QueueUrl=self.url, MaxNumberOfMessages=1, WaitTimeSeconds=int(wait_s),
            VisibilityTimeout=math.ceil(visibility_s),  # whole seconds, never shorter
            MessageSystemAttributeNames=["ApproximateReceiveCount"])
        messages = response.get("Messages") or []
        if not messages:
            return None
        m = messages[0]
        receives = int(m.get("Attributes", {}).get("ApproximateReceiveCount", 1))
        return Message(m["MessageId"], json.loads(m["Body"]), m["ReceiptHandle"], receives)

    def ack(self, message: Message) -> None:
        self.client.delete_message(QueueUrl=self.url, ReceiptHandle=message.receipt)

    def release(self, message: Message) -> None:
        self.client.change_message_visibility(QueueUrl=self.url, ReceiptHandle=message.receipt,
                                              VisibilityTimeout=0)

    def extend(self, message: Message, visibility_s: float) -> None:
        _check(0.0, visibility_s)
        try:
            self.client.change_message_visibility(
                QueueUrl=self.url, ReceiptHandle=message.receipt,
                VisibilityTimeout=math.ceil(visibility_s))
        except self.client.exceptions.ClientError as exc:
            error = exc.response.get("Error", {})
            code, text = error.get("Code", ""), error.get("Message", "").lower()
            if ("ReceiptHandle" in code or "NotInflight" in code
                    or (code == "InvalidParameterValue" and "receipt" in text)):
                raise LookupError(f"message {message.id} timed out; another worker may "
                                  "have it") from exc
            raise


def open_job_queue(settings: Settings) -> JobQueue:
    if settings.queue_backend == "sqs":
        from .blob import aws_client

        return SqsQueue(settings.sqs_queue_url, client=aws_client(
            "sqs", region=settings.aws_region, endpoint_url=settings.aws_endpoint_url))
    return MemoryQueue()
