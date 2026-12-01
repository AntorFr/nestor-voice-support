"""Per-satellite timings for wake word verification."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
import logging
import time
from typing import Protocol

_LOGGER = logging.getLogger(__name__)
satellite_id: ContextVar[str] = ContextVar("satellite_id", default="unknown satellite")


@contextmanager
def measure(stage: str) -> Iterator[None]:
    if not _LOGGER.isEnabledFor(logging.DEBUG):
        yield
        return
    started = time.monotonic()
    finished = False
    try:
        yield
        finished = True
    finally:
        _LOGGER.debug(
            "%s: %s%s (%.0f ms)",
            satellite_id.get(),
            stage,
            "" if finished else " interrupted",
            (time.monotonic() - started) * 1000,
        )


class Lock(Protocol):
    async def acquire(self) -> bool: ...

    def release(self) -> None: ...


@asynccontextmanager
async def timed_lock(lock: Lock, model: str) -> AsyncIterator[None]:
    with measure(f"waiting for {model}"):
        await lock.acquire()
    try:
        with measure(model):
            yield
    finally:
        lock.release()
