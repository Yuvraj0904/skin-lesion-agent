"""Regression tests for BoundedImageExecutor admission, cancellation, queueing, and shutdown."""

from __future__ import annotations

import asyncio
import threading

import pytest

from app.services.image_processing_service import BoundedImageExecutor
from app.tools.image_exceptions import ImageProcessingError


@pytest.mark.anyio
async def test_executor_holds_slot_until_running_worker_finishes_on_timeout() -> None:
    executor = BoundedImageExecutor(max_workers=1, max_queue=0)
    started = threading.Event()
    release = threading.Event()

    def slow_job() -> str:
        started.set()
        release.wait(timeout=2.0)
        return "done"

    task = asyncio.create_task(asyncio.wait_for(executor.run(slow_job), timeout=0.05))
    assert await asyncio.to_thread(started.wait, 1.0)

    with pytest.raises(TimeoutError):
        await task

    # Worker thread is still executing: slot MUST remain occupied.
    assert executor.in_flight == 1

    # Immediate new request must be rejected promptly with 503 SERVICE_BUSY.
    with pytest.raises(ImageProcessingError) as busy_exc:
        await executor.run(lambda: "should-not-run")
    assert busy_exc.value.status_code == 503
    assert busy_exc.value.code == "SERVICE_BUSY"

    release.set()
    for _ in range(50):
        if executor.in_flight == 0:
            break
        await asyncio.sleep(0.02)
    assert executor.in_flight == 0

    # Once worker genuinely completes, capacity is restored.
    assert await executor.run(lambda: "recovered") == "recovered"
    assert executor.in_flight == 0
    executor.shutdown()


@pytest.mark.anyio
async def test_executor_repeated_timeouts_and_bounded_queue_reject_excess() -> None:
    executor = BoundedImageExecutor(max_workers=1, max_queue=2)
    started = threading.Event()
    release = threading.Event()

    def blocking_job() -> str:
        started.set()
        release.wait(timeout=2.0)
        return "ok"

    # Occupy the sole worker thread.
    t1 = asyncio.create_task(executor.run(blocking_job))
    assert await asyncio.to_thread(started.wait, 1.0)

    # Queue 2 more jobs (fills max_queue=2 -> total in_flight=3), then cancel them while queued.
    t2 = asyncio.create_task(asyncio.wait_for(executor.run(blocking_job), timeout=0.05))
    t3 = asyncio.create_task(asyncio.wait_for(executor.run(blocking_job), timeout=0.05))
    await asyncio.sleep(0.01)
    assert executor.in_flight == 3

    # A 4th concurrent job exceeds max_workers + max_queue -> immediate 503 SERVICE_BUSY.
    with pytest.raises(ImageProcessingError) as busy_exc:
        await executor.run(lambda: "overflow")
    assert busy_exc.value.code == "SERVICE_BUSY"
    assert busy_exc.value.status_code == 503

    with pytest.raises(TimeoutError):
        await t2
    with pytest.raises(TimeoutError):
        await t3

    # Queued futures cancelled prior to execution release their slots,
    # while the actively running worker keeps its slot occupied.
    for _ in range(50):
        if executor.in_flight == 1:
            break
        await asyncio.sleep(0.02)
    assert executor.in_flight == 1

    release.set()
    assert await t1 == "ok"
    for _ in range(50):
        if executor.in_flight == 0:
            break
        await asyncio.sleep(0.02)
    assert executor.in_flight == 0
    executor.shutdown()


@pytest.mark.anyio
async def test_executor_worker_exception_and_submission_failure_release_slots() -> None:
    executor = BoundedImageExecutor(max_workers=1, max_queue=1)

    def boom() -> None:
        raise ValueError("worker failed")

    with pytest.raises(ValueError, match="worker failed"):
        await executor.run(boom)
    assert executor.in_flight == 0

    # Simulate submit() raising RuntimeError (shutdown race / pool failure)
    orig_submit = executor._pool.submit
    executor._pool.submit = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("pool closed"))  # type: ignore[method-assign]
    with pytest.raises(ImageProcessingError) as exc_info:
        await executor.run(lambda: "never")
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "SERVICE_UNAVAILABLE"
    assert executor.in_flight == 0
    executor._pool.submit = orig_submit  # type: ignore[method-assign]

    executor.shutdown()


@pytest.mark.anyio
async def test_executor_shutdown_rejects_subsequent_work_cleanly() -> None:
    executor = BoundedImageExecutor(max_workers=2, max_queue=2)
    executor.shutdown()
    assert executor.is_closed is True

    with pytest.raises(ImageProcessingError) as exc_info:
        await executor.run(lambda: "after-shutdown")
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "SERVICE_UNAVAILABLE"
    assert executor.in_flight == 0
