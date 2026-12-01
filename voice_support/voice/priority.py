"""Who goes first at the decoder and at Parakeet: the satellite that heard
the wake word best.

When two satellites are verified at once, the one that heard the wake word
better is the one that answers if it is the wake word, so its decode and
encodes go ahead of the other's. Nothing already running is interrupted: a
waiter only gets the model before waiters less urgent than itself.

On a Home Assistant Green, two satellites 50 ms apart, the later one clearer:
the clearer one's verdict took a median 1.13 s, 1.65 s for the slowest tenth
and 1.96 s at most, in arrival order; 1.08, 1.46 and 1.65 s with it going
first. The farther one's slowest tenth went from 1.23 to 1.50 s, and it only
answers when the clearer one is refused.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
from contextvars import ContextVar

urgency: ContextVar[float] = ContextVar("urgency", default=float("-inf"))
"""How urgent the current run's work is: how clearly it heard the wake word,
in dB (arbitration.clarity). Tasks a run starts inherit it, so its decode and
encodes wait with it. A run that did not say where its wake word is has none
and waits behind every run that did, as arbitration ranks it."""


class PriorityLock:
    """An asyncio lock that goes to the most urgent waiter, then the earliest.

    Urgency is read from ``urgency`` in the waiting task. Releasing hands the
    lock straight to the next waiter, so nothing can slip in between.
    """

    def __init__(self) -> None:
        self._held = False
        self._waiters: list[tuple[float, int, asyncio.Future[None]]] = []
        self._order = itertools.count()

    def locked(self) -> bool:
        return self._held

    async def acquire(self) -> bool:
        if not self._held:
            self._held = True
            return True
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        # Most urgent first: the heap pops the smallest.
        heapq.heappush(self._waiters, (-urgency.get(), next(self._order), future))
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                # Handed the lock as it was cancelled: hand it on.
                self.release()
            raise
        return True

    def release(self) -> None:
        if not self._held:
            raise RuntimeError("Lock is not acquired.")
        while self._waiters:
            _, _, future = heapq.heappop(self._waiters)
            if not future.done():
                future.set_result(None)  # still held: it passes to that waiter
                return
        self._held = False

    async def __aenter__(self) -> None:
        await self.acquire()

    async def __aexit__(self, *exc_info: object) -> None:
        self.release()
