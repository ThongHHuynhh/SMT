"""Background jobs for async nodes (``NodeSpec.asynchronous``).

One worker thread per engine runs jobs one at a time, oldest first. Each tick the engine
first takes a node's finished jobs (in submission order), then hands over the new one.
Results and failure reports come out in submission order per node; a job refused while
older jobs of the node are still out gets its report queued behind them.

A job that runs past its timeout is abandoned: its worker is retired and the jobs waiting
behind it move to a new worker. The abandoned call finishes on its own (threads cannot be
killed) and its result is dropped. While ``MAX_STUCK_JOBS`` abandoned calls are still
running, no new worker starts: waiting and new jobs are refused (and reported) instead.
Workers are daemon threads, so a hung model call never blocks the process from exiting.

Locking: every queue, job field and worker change happens under one condition lock,
which is never held while a handler or a failure report runs. ``close`` therefore
returns as soon as it gets that lock, even while a tick or a job is stuck.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.platform.context import NodeContext, NodeSkip
from app.platform.registry import AsyncPolicy

MAX_STUCK_JOBS = 2
LATENCY_SAMPLES = 200  # recent job run times kept per node for the status

Run = Callable[["Job"], dict[str, Any]]
Report = Callable[["Job", str], dict[str, Any] | None]


class JobState(StrEnum):
    WAITING = "waiting"
    RUNNING = "running"
    DONE = "done"
    REFUSED = "refused"  # never ran; reported when its turn comes


@dataclass(slots=True, eq=False)
class Job:
    node_id: str
    ctx: NodeContext
    inputs: dict[str, Any] | None
    timeout_s: float
    state: JobState = JobState.WAITING
    worker: "_Worker | None" = None
    started: float | None = None  # monotonic
    finished: float | None = None
    outputs: dict[str, Any] | None = None
    error: Exception | None = None
    reason: str = ""  # why it was refused
    reported: bool = False  # refused at admission: its problem is already in a tick status
    discarded: bool = False  # abandoned, reset or closed: a late result is thrown away
    queued: float = 0.0  # monotonic, when the tick handed it over


@dataclass(slots=True)
class NodeStats:
    """Counters per async node since the engine started (written by the tick thread)."""

    submitted: int = 0
    completed: int = 0
    rejected: int = 0  # refused at admission (queue full, stuck calls)
    timeouts: int = 0
    failed: int = 0
    run_s: deque[float] = field(default_factory=lambda: deque(maxlen=LATENCY_SAMPLES))
    wait_s: deque[float] = field(default_factory=lambda: deque(maxlen=LATENCY_SAMPLES))


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3)


@dataclass(slots=True)
class Step:
    """What one tick got from one async node."""

    outputs: list[dict[str, Any]] = field(default_factory=list)  # oldest first
    problems: list[tuple[str, Exception | None]] = field(default_factory=list)
    skips: list[str] = field(default_factory=list)
    succeeded: bool = False  # at least one job returned normally
    submitted: bool = False
    pending: int = 0
    closed: bool = False


class _Worker:
    def __init__(self, cond: threading.Condition, run: Run) -> None:
        self._cond = cond
        self._run = run
        self.queue: deque[Job] = deque()
        self.retired = False
        self.current: Job | None = None
        self.thread = threading.Thread(target=self._loop, name="vi-async", daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self._next():
            pass

    def _next(self) -> bool:
        """Run one job. A separate frame, so nothing of the job stays alive while idle."""
        with self._cond:
            while not self.queue and not self.retired:
                self._cond.wait()
            if self.retired:
                return False
            job = self.queue.popleft()
            job.state, job.worker, job.started = JobState.RUNNING, self, time.monotonic()
            self.current = job
        outputs: dict[str, Any] | None = None
        error: Exception | None = None
        try:
            outputs = self._run(job)
        except Exception as exc:  # NodeSkip included; the tick sorts them out
            error = exc
        with self._cond:
            if not job.discarded:  # a discarded job keeps no result, frames or traceback
                job.outputs, job.error = outputs, error
            job.finished, job.state = time.monotonic(), JobState.DONE
            self.current = None
            return not self.retired


class AsyncJobs:
    def __init__(self, run: Run, *, inline: bool) -> None:
        self._run = run
        self.inline = inline
        self._cond = threading.Condition()
        self._closed = False
        self._worker: _Worker | None = None
        self._abandoned: list[Job] = []  # timed out, still running on a retired worker
        self._jobs: dict[str, deque[Job]] = {}
        self._stats: dict[str, NodeStats] = {}

    def stats(self) -> dict[str, dict[str, Any]]:
        """Per async node: queue length and oldest age, counts, run and wait times."""
        now = time.monotonic()
        with self._cond:
            ages = {node: [now - j.queued for j in queue
                           if j.state in (JobState.WAITING, JobState.RUNNING)]
                    for node, queue in self._jobs.items()}
        out: dict[str, dict[str, Any]] = {}
        for node, s in list(self._stats.items()):
            run, wait = list(s.run_s.copy()), list(s.wait_s.copy())  # copy is atomic
            waiting = ages.get(node, [])
            out[node] = {"pending": len(waiting),
                         "oldest_age_s": round(max(waiting), 3) if waiting else None,
                         "submitted": s.submitted, "completed": s.completed,
                         "rejected": s.rejected, "timeouts": s.timeouts, "failed": s.failed,
                         "run_s_p50": _quantile(run, 0.5), "run_s_p95": _quantile(run, 0.95),
                         "wait_s_p50": _quantile(wait, 0.5), "wait_s_p95": _quantile(wait, 0.95)}
        return out

    def _node_stats(self, node_id: str) -> NodeStats:
        stats = self._stats.get(node_id)
        if stats is None:
            stats = self._stats[node_id] = NodeStats()
        return stats

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._retire()
            self._drop_all()
            for job in self._abandoned:
                job.inputs = job.outputs = job.error = None
            self._abandoned.clear()  # terminal: nothing is admitted any more

    def reset(self) -> None:
        """Drop every job (a redeploy). A running job finishes unseen and counts as stuck
        until it does, so resets cannot start unlimited threads."""
        with self._cond:
            self._retire()
            self._drop_all()

    def pending(self) -> int:
        with self._cond:
            return sum(self._active(queue) for queue in self._jobs.values())

    def stuck_jobs(self) -> int:
        with self._cond:
            return self._stuck()

    # --- under the lock ------------------------------------------------------------------

    def _stuck(self) -> int:
        self._abandoned = [j for j in self._abandoned if j.state is JobState.RUNNING]
        return len(self._abandoned)

    @staticmethod
    def _active(queue: deque[Job]) -> int:
        return sum(1 for j in queue if j.state in (JobState.WAITING, JobState.RUNNING))

    def _drop_all(self) -> None:
        for queue in self._jobs.values():
            for job in queue:
                job.inputs = job.outputs = job.error = None
        self._jobs.clear()

    def _abandon(self, job: Job) -> None:
        job.discarded = True
        if job.state is JobState.RUNNING and job not in self._abandoned:
            self._abandoned.append(job)

    def _retire(self, worker: "_Worker | None" = None) -> list[Job]:
        """Stop ``worker`` (default: the current one); returns its jobs not yet started.
        The call it is running, if any, is abandoned."""
        worker = worker or self._worker
        if worker is None:
            return []
        if worker is self._worker:
            self._worker = None
        worker.retired = True
        if worker.current is not None:
            self._abandon(worker.current)
        waiting = list(worker.queue)
        worker.queue.clear()
        self._cond.notify_all()
        return waiting

    def _submit(self, jobs: list[Job]) -> None:
        if self._worker is None:
            self._worker = _Worker(self._cond, self._run)
        self._worker.queue.extend(jobs)
        self._cond.notify_all()

    def _refusal(self, active: int, policy: AsyncPolicy) -> str | None:
        if self._closed:
            return "skipped: the engine is stopping"
        if self._stuck() >= MAX_STUCK_JOBS:
            return f"skipped: {self._stuck()} earlier jobs are stuck"
        if active >= policy.max_pending:
            return f"skipped: {active} jobs still pending (max {policy.max_pending})"
        return None

    def _take(self, queue: deque[Job]) -> tuple[str, Job] | None:
        """Pop the next finished, refused or overdue job of a node, if its turn has come."""
        if not queue:
            return None
        job = queue[0]
        if job.state in (JobState.DONE, JobState.REFUSED):
            queue.popleft()
            return job.state.value, job
        if job.state is JobState.RUNNING and job.started is not None \
                and time.monotonic() - job.started > job.timeout_s:
            queue.popleft()
            self._abandon(job)
            if job.worker is not None:
                waiting = self._retire(job.worker)  # only the worker stuck on this job
                if waiting and self._stuck() >= MAX_STUCK_JOBS:
                    for other in waiting:  # no new thread: report them in their turn
                        other.state = JobState.REFUSED
                        other.reason = f"skipped: {self._stuck()} earlier jobs are stuck"
                elif waiting:
                    self._submit(waiting)
            return "timeout", job
        return None

    # --- per tick (tick thread) ----------------------------------------------------------

    def step(self, node_id: str, policy: AsyncPolicy, timeout_s: float, ctx: NodeContext,
             inputs: dict[str, Any] | None, report: Report) -> Step:
        step = Step()

        def fail(job: Job, reason: str, error: Exception | None = None) -> None:
            step.problems.append((reason, error))
            outputs = report(job, reason)
            if outputs is not None:
                step.outputs.append(outputs)

        with self._cond:
            if self._closed:
                step.closed = True
                return step
            queue = self._jobs.setdefault(node_id, deque())
        while True:
            with self._cond:
                if self._closed:
                    step.closed = True
                    return step
                taken = self._take(queue)
            if taken is None:
                break
            kind, job = taken
            self._settle(kind, job, step, fail)
        if inputs is not None:
            step.submitted = True
            job = Job(node_id, ctx, inputs, timeout_s, queued=time.monotonic())
            self._node_stats(node_id).submitted += 1
            if self.inline:
                self._run_inline(job, step, fail)
            else:
                self._admit(job, queue, policy, step, report)
        with self._cond:
            step.pending = self._active(queue)
        return step

    def _settle(self, kind: str, job: Job, step: Step,
                fail: Callable[[Job, str, Exception | None], None]) -> None:
        """Turn a taken job into outputs, a skip or a reported problem (lock not held)."""
        stats = self._node_stats(job.node_id)
        if job.started is not None:
            stats.wait_s.append(max(0.0, job.started - job.queued))
        if kind == "timeout":
            stats.timeouts += 1
            fail(job, f"timed out after {job.timeout_s:g} s", None)
        elif kind == JobState.REFUSED.value:
            if job.reported:
                if job.outputs is not None:
                    step.outputs.append(job.outputs)
            else:
                fail(job, job.reason, None)
        else:
            assert job.started is not None and job.finished is not None
            error = job.error
            stats.run_s.append(job.finished - job.started)
            if job.finished - job.started > job.timeout_s:
                stats.timeouts += 1
                fail(job, f"timed out after {job.timeout_s:g} s", None)
            elif isinstance(error, NodeSkip):
                step.skips.append(str(error))
            elif error is not None:
                stats.failed += 1
                fail(job, f"failed: {type(error).__name__}: {error}", error)
            else:
                assert job.outputs is not None
                stats.completed += 1
                step.outputs.append(job.outputs)
                step.succeeded = True
        job.inputs = job.outputs = job.error = None  # release frames and tracebacks

    def _admit(self, job: Job, queue: deque[Job], policy: AsyncPolicy, step: Step,
               report: Report) -> None:
        with self._cond:
            reason = self._refusal(self._active(queue), policy)
            if reason is None:
                queue.append(job)
                self._submit([job])
                return
        self._node_stats(job.node_id).rejected += 1
        step.problems.append((reason, None))  # in this tick's status at once
        outputs = report(job, reason)
        job.inputs = None
        if outputs is None:
            return  # nothing to emit; the status above already says it
        with self._cond:
            deferred = sum(1 for j in queue if j.state is JobState.REFUSED)
            if queue and not self._closed and deferred < policy.max_pending:
                # older jobs are still out: the report waits for its turn (bounded)
                job.state, job.outputs, job.reported = JobState.REFUSED, outputs, True
                queue.append(job)
                return
        step.outputs.append(outputs)  # past the bound: out of turn rather than lost

    def _run_inline(self, job: Job, step: Step,
                    fail: Callable[[Job, str, Exception | None], None]) -> None:
        """File runs: run in the tick and wait, so results are repeatable. No timeout."""
        try:
            outputs = self._run(job)
        except NodeSkip as skip:
            step.skips.append(str(skip))
        except Exception as exc:
            fail(job, f"failed: {type(exc).__name__}: {exc}", exc)
        else:
            self._node_stats(job.node_id).completed += 1
            step.outputs.append(outputs)
            step.succeeded = True
        job.inputs = None

