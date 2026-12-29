"""Fair cross-request async priority semaphore with anti-starvation aging for Luma vLLM dispatch."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

PRIORITY_HIGH = 10
PRIORITY_NORMAL = 50
PRIORITY_LOW = 90

_NAMED_PRIORITIES: dict[str, int] = {
    "high": PRIORITY_HIGH,
    "urgent": PRIORITY_HIGH,
    "small": PRIORITY_HIGH,
    "normal": PRIORITY_NORMAL,
    "medium": PRIORITY_NORMAL,
    "default": PRIORITY_NORMAL,
    "low": PRIORITY_LOW,
    "background": PRIORITY_LOW,
    "large": PRIORITY_LOW,
}


def parse_priority_header(raw: str | None) -> int | None:
    """Parse an optional ``X-Priority`` header (``high|normal|low`` or ``0..100``) into a numeric priority."""
    if raw is None:
        return None
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return None
    if cleaned in _NAMED_PRIORITIES:
        return _NAMED_PRIORITIES[cleaned]
    try:
        return max(0, min(100, int(cleaned)))
    except ValueError:
        return None


def resolve_request_priority(header_val: str | None, num_pages: int) -> int:
    """Resolve effective dispatch priority (lower number = higher urgency) with page-count auto-scoring."""
    parsed = parse_priority_header(header_val)
    if parsed is not None:
        return parsed
    pages = max(1, int(num_pages))
    if pages <= 4:
        return PRIORITY_HIGH
    if pages <= 20:
        return PRIORITY_NORMAL
    return PRIORITY_LOW


class _PrioritySlot:
    """Reusable async context manager binding a priority level to an ``AsyncPrioritySemaphore``."""

    __slots__ = ("_sem", "_priority")

    def __init__(self, sem: AsyncPrioritySemaphore, priority: int) -> None:
        self._sem = sem
        self._priority = priority

    async def __aenter__(self) -> None:
        await self._sem.acquire(self._priority)

    async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self._sem.release()


@dataclass
class _PriorityWaiter:
    base_priority: float
    enqueued_at: float
    seq: int
    fut: asyncio.Future[None]
    cancelled: bool = False


class AsyncPrioritySemaphore:
    """Global async concurrency limiter with lower-is-higher priority ordering and linear anti-starvation aging.

    Each waiting page's effective score decreases by ``1.0`` per ``aging_sec`` seconds waited, so small
    high-priority requests (``10``) jump ahead of large batch backlogs (``90``) without starving large jobs.
    """

    def __init__(self, limit: int, *, aging_sec: float = 2.0) -> None:
        self._limit = max(1, int(limit))
        self._aging_sec = max(0.05, float(aging_sec))
        self._inflight = 0
        self._seq = 0
        self._waiters: list[_PriorityWaiter] = []

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def inflight(self) -> int:
        return self._inflight

    @property
    def queued(self) -> int:
        return sum(1 for w in tuple(self._waiters) if not w.cancelled and not w.fut.done())

    def stats(self) -> dict[str, int]:
        return {
            "max_inflight_pages": self._limit,
            "inflight_pages": self._inflight,
            "queued_pages": self.queued,
        }

    async def acquire(self, priority: int = PRIORITY_NORMAL) -> None:
        if self._inflight < self._limit and not self._waiters:
            self._inflight += 1
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        waiter = _PriorityWaiter(
            base_priority=float(priority),
            enqueued_at=time.monotonic(),
            seq=self._seq,
            fut=fut,
        )
        self._waiters.append(waiter)
        try:
            await fut
        except BaseException:
            waiter.cancelled = True
            try:
                self._waiters.remove(waiter)
            except ValueError:
                pass
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                self.release()
            raise

    def release(self) -> None:
        now = time.monotonic()
        live = [w for w in self._waiters if not w.cancelled and not w.fut.done()]
        self._waiters = live
        while self._waiters:
            best_idx = 0
            best_key = (
                self._waiters[0].base_priority - (now - self._waiters[0].enqueued_at) / self._aging_sec,
                self._waiters[0].seq,
            )
            for idx in range(1, len(self._waiters)):
                w = self._waiters[idx]
                key = (w.base_priority - (now - w.enqueued_at) / self._aging_sec, w.seq)
                if key < best_key:
                    best_key = key
                    best_idx = idx
            chosen = self._waiters.pop(best_idx)
            if not chosen.cancelled and not chosen.fut.done():
                chosen.fut.set_result(None)
                return
        self._inflight = max(0, self._inflight - 1)

    def slot(self, priority: int = PRIORITY_NORMAL) -> _PrioritySlot:
        return _PrioritySlot(self, priority)

    async def __aenter__(self) -> AsyncPrioritySemaphore:
        await self.acquire(PRIORITY_NORMAL)
        return self

    async def __aexit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self.release()


__all__ = [
    "AsyncPrioritySemaphore",
    "PRIORITY_HIGH",
    "PRIORITY_LOW",
    "PRIORITY_NORMAL",
    "parse_priority_header",
    "resolve_request_priority",
]
