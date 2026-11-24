"""Single-thread scheduler: one worker runs every model call.

Waiting clips (FIFO) always run before any live-stream pass; passes are served
round-robin across streams, one pending pass per stream. A running job is never
interrupted. Awaiters live on an asyncio loop; the worker thread only ever hands
results back through ``loop.call_soon_threadsafe``.
"""
from __future__ import annotations

import asyncio
import threading
from collections import deque
from typing import Callable, TypeVar

T = TypeVar("T")


class QueueFull(Exception):
    """Too many clips are already waiting."""


class ClipTimeout(Exception):
    """A clip did not finish within its timeout (queue wait + run)."""


class _Job:
    __slots__ = ("fn", "loop", "future", "running")

    def __init__(self, fn: Callable[[], object]):
        self.fn = fn
        self.loop = asyncio.get_running_loop()
        self.future: asyncio.Future = self.loop.create_future()
        self.running = False


def _settle(future: asyncio.Future, value, exc) -> None:
    # Runs on the job's loop. The awaiter may have cancelled or timed out.
    if future.done():
        return
    if exc is not None:
        future.set_exception(exc)
    else:
        future.set_result(value)


class Scheduler:
    def __init__(self, max_clips: int = 8):
        self._max_clips = max_clips
        self._cond = threading.Condition()
        self._clips: deque[_Job] = deque()
        self._passes: dict[str, _Job] = {}
        self._pass_order: deque[str] = deque()  # streams with a waiting pass
        self._stopping = False
        self._thread: threading.Thread | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        with self._cond:
            if self._thread is not None:
                return
            self._stopping = False
            self._thread = threading.Thread(
                target=self._run, name="transcribe-scheduler", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._stopping = True
            dropped = list(self._clips) + list(self._passes.values())
            self._clips.clear()
            self._passes.clear()
            self._pass_order.clear()
            self._cond.notify_all()
            thread = self._thread
        for job in dropped:
            self._deliver(job, None, RuntimeError("scheduler stopped"))
        if thread is not None:
            thread.join()

    # -- submission --------------------------------------------------------
    async def submit_clip(self, fn: Callable[[], T], timeout: float = 120) -> T:
        job = _Job(fn)
        with self._cond:
            if self._stopping:
                raise RuntimeError("scheduler stopped")
            if len(self._clips) >= self._max_clips:
                raise QueueFull()
            self._clips.append(job)
            self._cond.notify()
        try:
            done, _ = await asyncio.wait({job.future}, timeout=timeout)
        except asyncio.CancelledError:
            self._abandon(job)
            raise
        if not done:
            self._abandon(job)
            raise ClipTimeout()
        return job.future.result()

    async def submit_pass(self, stream_id: str, fn: Callable[[], T]) -> T | None:
        job = _Job(fn)
        replaced = None
        with self._cond:
            if self._stopping:
                raise RuntimeError("scheduler stopped")
            replaced = self._passes.get(stream_id)
            if replaced is None:
                self._pass_order.append(stream_id)
            self._passes[stream_id] = job
            self._cond.notify()
        if replaced is not None:
            self._deliver(replaced, None, None)
        try:
            return await job.future
        except asyncio.CancelledError:
            self._abandon(job)
            raise

    def forget_stream(self, stream_id: str) -> None:
        with self._cond:
            job = self._passes.pop(stream_id, None)
            if job is not None:
                self._pass_order.remove(stream_id)
        if job is not None:
            self._deliver(job, None, None)

    # -- internals ---------------------------------------------------------
    def _abandon(self, job: _Job) -> None:
        """Awaiter gave up (cancel/timeout): a waiting job never runs; a running
        one finishes and its result is discarded by the cancelled future."""
        with self._cond:
            try:
                self._clips.remove(job)
            except ValueError:
                for sid, p in list(self._passes.items()):
                    if p is job:
                        del self._passes[sid]
                        self._pass_order.remove(sid)
                        break
        job.future.cancel()

    def _deliver(self, job: _Job, value, exc) -> None:
        try:
            job.loop.call_soon_threadsafe(_settle, job.future, value, exc)
        except RuntimeError:
            pass  # the awaiter's loop is already closed

    def _clip_count(self) -> int:
        with self._cond:
            return len(self._clips)

    def _pass_count(self) -> int:
        with self._cond:
            return len(self._passes)

    def _next(self) -> _Job | None:
        """Called with the lock held; blocks until a job or stop."""
        while not self._stopping:
            if self._clips:
                job = self._clips.popleft()
            elif self._pass_order:
                job = self._passes.pop(self._pass_order.popleft())
            else:
                self._cond.wait()
                continue
            job.running = True
            return job
        return None

    def _run(self) -> None:
        while True:
            with self._cond:
                job = self._next()
            if job is None:
                return
            try:
                value, exc = job.fn(), None
            except BaseException as e:  # goes to this awaiter only
                value, exc = None, e
            self._deliver(job, value, exc)
