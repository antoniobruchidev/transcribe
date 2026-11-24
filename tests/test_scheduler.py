import asyncio
import threading

import pytest

from transcribe.scheduler import ClipTimeout, QueueFull, Scheduler


@pytest.fixture
def sched():
    s = Scheduler()
    s.start()
    yield s
    s.stop()


def _blocker(sched):
    """Occupy the worker; returns (release_event, entered_event)."""
    release, entered = threading.Event(), threading.Event()

    def fn():
        entered.set()
        release.wait()

    return release, entered, fn


async def _spin(cond, tries=2000):
    for _ in range(tries):
        if cond():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition not reached")


def test_clip_runs_before_waiting_passes(sched):
    order = []
    release, entered, block = _blocker(sched)

    async def main():
        b = asyncio.create_task(sched.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        p1 = asyncio.create_task(sched.submit_pass("A", lambda: order.append("p1")))
        await _spin(lambda: sched._pass_count() == 1)
        c1 = asyncio.create_task(sched.submit_clip(lambda: order.append("c1")))
        await _spin(lambda: sched._clip_count() == 1)
        release.set()
        await asyncio.gather(b, p1, c1)

    asyncio.run(main())
    assert order == ["c1", "p1"]


def test_passes_round_robin(sched):
    order = []
    release, entered, block = _blocker(sched)

    async def main():
        b = asyncio.create_task(sched.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        tasks = []
        for sid in ("A", "B"):
            tasks.append(asyncio.create_task(
                sched.submit_pass(sid, lambda sid=sid: order.append(sid))))
            await _spin(lambda: sched._pass_count() == len(tasks))
        release.set()
        await asyncio.gather(b, *tasks)
        # second round: A, B again, A first since it ran first
        release2, entered2, block2 = _blocker(sched)
        b2 = asyncio.create_task(sched.submit_clip(block2))
        await asyncio.to_thread(entered2.wait)
        t2 = []
        for sid in ("B", "A"):
            t2.append(asyncio.create_task(
                sched.submit_pass(sid, lambda sid=sid: order.append(sid))))
            await _spin(lambda: sched._pass_count() == len(t2))
        release2.set()
        await asyncio.gather(b2, *t2)

    asyncio.run(main())
    assert order == ["A", "B", "B", "A"]


def test_newer_pass_replaces_waiting_one(sched):
    ran = []
    release, entered, block = _blocker(sched)

    async def main():
        b = asyncio.create_task(sched.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        old = asyncio.create_task(sched.submit_pass("A", lambda: ran.append("old") or "old"))
        await _spin(lambda: sched._pass_count() == 1)
        new = asyncio.create_task(sched.submit_pass("A", lambda: ran.append("new") or "new"))
        assert await old is None
        release.set()
        assert await new == "new"
        await b

    asyncio.run(main())
    assert ran == ["new"]


def test_ninth_clip_is_queue_full(sched):
    release, entered, block = _blocker(sched)

    async def main():
        b = asyncio.create_task(sched.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        waiting = []
        for i in range(8):
            waiting.append(asyncio.create_task(sched.submit_clip(lambda i=i: i)))
            await _spin(lambda: sched._clip_count() == len(waiting))
        with pytest.raises(QueueFull):
            await sched.submit_clip(lambda: 99)
        release.set()
        assert await asyncio.gather(*waiting) == list(range(8))
        await b

    asyncio.run(main())


def test_timeout_covers_queue_wait(sched):
    ran = []
    release, entered, block = _blocker(sched)

    async def main():
        b = asyncio.create_task(sched.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        with pytest.raises(ClipTimeout):
            await sched.submit_clip(lambda: ran.append("late"), timeout=0.2)
        assert sched._clip_count() == 0
        release.set()
        await b
        await sched.submit_clip(lambda: None)  # worker has moved past

    asyncio.run(main())
    assert ran == []


def test_timeout_while_running_discards_result(sched):
    release, entered, block = _blocker(sched)

    async def main():
        with pytest.raises(ClipTimeout):
            t = asyncio.create_task(sched.submit_clip(block, timeout=0.2))
            await t
        release.set()
        assert await sched.submit_clip(lambda: "next") == "next"

    asyncio.run(main())


def test_cancelled_clip_never_runs(sched):
    ran = []
    release, entered, block = _blocker(sched)

    async def main():
        b = asyncio.create_task(sched.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        c = asyncio.create_task(sched.submit_clip(lambda: ran.append("c")))
        await _spin(lambda: sched._clip_count() == 1)
        c.cancel()
        with pytest.raises(asyncio.CancelledError):
            await c
        assert sched._clip_count() == 0
        release.set()
        await b
        await sched.submit_clip(lambda: None)

    asyncio.run(main())
    assert ran == []


def test_engine_error_does_not_kill_worker(sched):
    def boom():
        raise RuntimeError("boom")

    async def main():
        with pytest.raises(RuntimeError, match="boom"):
            await sched.submit_clip(boom)
        assert await sched.submit_clip(lambda: "ok") == "ok"
        with pytest.raises(RuntimeError, match="boom"):
            await sched.submit_pass("A", boom)
        assert await sched.submit_pass("A", lambda: "ok2") == "ok2"

    asyncio.run(main())


def test_forget_stream_drops_waiting_pass(sched):
    ran = []
    release, entered, block = _blocker(sched)

    async def main():
        b = asyncio.create_task(sched.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        p = asyncio.create_task(sched.submit_pass("A", lambda: ran.append("a")))
        await _spin(lambda: sched._pass_count() == 1)
        sched.forget_stream("A")
        assert await p is None
        release.set()
        await b

    asyncio.run(main())
    assert ran == []


def test_stop_fails_waiting_jobs_and_ends_thread():
    s = Scheduler()
    s.start()
    release, entered, block = _blocker(s)

    async def main():
        b = asyncio.create_task(s.submit_clip(block))
        await asyncio.to_thread(entered.wait)
        c = asyncio.create_task(s.submit_clip(lambda: 1))
        p = asyncio.create_task(s.submit_pass("A", lambda: 2))
        await _spin(lambda: s._clip_count() == 1 and s._pass_count() == 1)
        stopper = threading.Thread(target=s.stop)
        stopper.start()
        await _spin(lambda: s._stopping)
        release.set()
        await asyncio.to_thread(stopper.join)
        await b
        with pytest.raises(RuntimeError):
            await c
        with pytest.raises(RuntimeError):
            await p
        with pytest.raises(RuntimeError):
            await s.submit_clip(lambda: 3)

    asyncio.run(main())
    assert not s._thread.is_alive()
