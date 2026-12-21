"""First-come, first-served admission control for a fixed number of model slots."""

import asyncio
import itertools
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class SchedulerConfig:
    max_concurrency: int
    max_queue: int
    queue_timeout_s: float
    slot_context_tokens: int
    min_free_vram_mib: float


class Rejected(Exception):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


class Slot:
    def __init__(self, scheduler: "Scheduler") -> None:
        self._scheduler = scheduler
        self._released = False

    async def release(self) -> None:
        if not self._released:
            self._released = True
            await self._scheduler._release()


class Scheduler:
    """Admits a request when a slot is free, it is first in line, and enough VRAM is free.

    A request whose prompt and completion cannot fit in one slot's context is rejected at once
    instead of failing inside the model server.
    """

    RECHECK_S = 0.25

    def __init__(self, config: SchedulerConfig, free_vram_mib: Callable[[], float]) -> None:
        self.config = config
        self._free_vram_mib = free_vram_mib
        self._condition = asyncio.Condition()
        self._line: deque[int] = deque()
        self._tickets = itertools.count()
        self.active = 0
        self.rejected_total = 0

    @property
    def queued(self) -> int:
        return len(self._line)

    def snapshot(self) -> dict:
        return {
            "active": self.active,
            "queued": self.queued,
            "max_concurrency": self.config.max_concurrency,
            "max_queue": self.config.max_queue,
            "rejected_total": self.rejected_total,
        }

    def _reject(self, status: int, reason: str) -> Rejected:
        self.rejected_total += 1
        return Rejected(status, reason)

    def _can_start(self, ticket: int) -> bool:
        return (
            self._line[0] == ticket
            and self.active < self.config.max_concurrency
            and self._free_vram_mib() >= self.config.min_free_vram_mib
        )

    async def acquire(self, tokens: int) -> Slot:
        if tokens > self.config.slot_context_tokens:
            raise self._reject(
                400,
                f"prompt plus max_tokens is {tokens} tokens; "
                f"a slot holds {self.config.slot_context_tokens}",
            )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.config.queue_timeout_s
        async with self._condition:
            if len(self._line) >= self.config.max_queue:
                raise self._reject(429, "queue is full")
            ticket = next(self._tickets)
            self._line.append(ticket)
            try:
                while not self._can_start(ticket):
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise self._reject(503, "timed out waiting for a free slot")
                    try:
                        await asyncio.wait_for(
                            self._condition.wait(), min(remaining, self.RECHECK_S)
                        )
                    except TimeoutError:
                        pass
                self.active += 1
            finally:
                self._line.remove(ticket)
                self._condition.notify_all()
        return Slot(self)

    async def _release(self) -> None:
        async with self._condition:
            self.active -= 1
            self._condition.notify_all()
