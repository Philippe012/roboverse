import asyncio

import pytest

from serving.gateway.scheduler import Rejected, Scheduler, SchedulerConfig


def make(free_vram: list[float] | None = None, **overrides: float) -> Scheduler:
    settings = {
        "max_concurrency": 2,
        "max_queue": 2,
        "queue_timeout_s": 0.5,
        "slot_context_tokens": 100,
        "min_free_vram_mib": 0,
    }
    vram = free_vram if free_vram is not None else [1e9]
    return Scheduler(SchedulerConfig(**(settings | overrides)), lambda: vram[0])


def test_rejects_request_larger_than_a_slot() -> None:
    async def run() -> None:
        with pytest.raises(Rejected) as error:
            await make().acquire(101)
        assert error.value.status == 400

    asyncio.run(run())


def test_limits_concurrency_and_serves_in_order() -> None:
    async def run() -> None:
        scheduler = make()
        first, second = await scheduler.acquire(10), await scheduler.acquire(10)
        order: list[int] = []

        async def wait(i: int) -> None:
            slot = await scheduler.acquire(10)
            order.append(i)
            await slot.release()

        waiters = [asyncio.create_task(wait(i)) for i in range(2)]
        await asyncio.sleep(0.05)
        assert scheduler.active == 2 and scheduler.queued == 2
        await first.release()
        await second.release()
        await asyncio.gather(*waiters)
        assert order == [0, 1] and scheduler.active == 0

    asyncio.run(run())


def test_rejects_when_queue_is_full() -> None:
    async def run() -> None:
        scheduler = make(max_concurrency=1, max_queue=1)
        slot = await scheduler.acquire(10)
        waiter = asyncio.create_task(scheduler.acquire(10))
        await asyncio.sleep(0.05)
        with pytest.raises(Rejected) as error:
            await scheduler.acquire(10)
        assert error.value.status == 429
        await slot.release()
        await (await waiter).release()

    asyncio.run(run())


def test_times_out_while_vram_is_low_then_admits_when_it_frees() -> None:
    async def run() -> None:
        vram = [50.0]
        scheduler = make(vram, min_free_vram_mib=100, queue_timeout_s=0.3)
        with pytest.raises(Rejected) as error:
            await scheduler.acquire(10)
        assert error.value.status == 503

        waiter = asyncio.create_task(scheduler.acquire(10))
        await asyncio.sleep(0.1)
        vram[0] = 200.0
        await (await asyncio.wait_for(waiter, 1)).release()
        assert scheduler.rejected_total == 1

    asyncio.run(run())


def test_release_is_idempotent() -> None:
    async def run() -> None:
        scheduler = make()
        slot = await scheduler.acquire(10)
        await slot.release()
        await slot.release()
        assert scheduler.active == 0

    asyncio.run(run())
