"""The lock the decoder and Parakeet are taken with: the most urgent waiter
first, then the earliest, and never two holders."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice.priority import PriorityLock, urgency  # noqa: E402

HOLD_SECONDS = 0.05


async def take(lock, name, how_urgent, order, holders):
    urgency.set(how_urgent)
    async with lock:
        holders.append(name)
        assert len(holders) == 1, holders
        order.append(name)
        await asyncio.sleep(HOLD_SECONDS)
        holders.remove(name)


async def queue_up(lock, waiters):
    """``waiters`` (name, urgency) wait in this order behind a holder."""
    order, holders = [], []
    tasks = [asyncio.create_task(take(lock, "holder", 0.0, order, holders))]
    await asyncio.sleep(0)
    for name, how_urgent in waiters:
        tasks.append(asyncio.create_task(take(lock, name, how_urgent, order, holders)))
        await asyncio.sleep(0)
    await asyncio.gather(*tasks)
    return order


async def test_the_most_urgent_waiter_goes_next_whenever_it_arrived():
    order = await queue_up(PriorityLock(), [("far", 5.0), ("near", 20.0), ("middle", 10.0)])
    assert order == ["holder", "near", "middle", "far"]


async def test_equally_urgent_waiters_go_in_the_order_they_came():
    order = await queue_up(PriorityLock(), [("first", 5.0), ("second", 5.0), ("third", 5.0)])
    assert order == ["holder", "first", "second", "third"]


async def test_a_run_without_a_clarity_waits_behind_those_with_one():
    order, holders = [], []
    lock = PriorityLock()
    holder = asyncio.create_task(take(lock, "holder", 0.0, order, holders))
    await asyncio.sleep(0)

    async def unmeasured():
        async with lock:  # urgency never set in this task
            order.append("unmeasured")

    tasks = [asyncio.create_task(unmeasured())]
    await asyncio.sleep(0)
    tasks.append(asyncio.create_task(take(lock, "measured", -30.0, order, holders)))
    await asyncio.gather(holder, *tasks)
    assert order == ["holder", "measured", "unmeasured"]


async def test_tasks_started_by_a_run_wait_with_its_urgency():
    order, holders = [], []
    lock = PriorityLock()
    holder = asyncio.create_task(take(lock, "holder", 0.0, order, holders))
    await asyncio.sleep(0)

    async def run(name, how_urgent):
        urgency.set(how_urgent)

        async def decode():  # as the verifier's background decode is
            async with lock:
                order.append(name)

        await asyncio.ensure_future(decode())

    far = asyncio.create_task(run("far", 3.0))
    await asyncio.sleep(0)
    near = asyncio.create_task(run("near", 9.0))
    await asyncio.gather(holder, far, near)
    assert order == ["holder", "near", "far"]


async def test_a_waiter_that_gives_up_is_skipped():
    order, holders = [], []
    lock = PriorityLock()
    holder = asyncio.create_task(take(lock, "holder", 0.0, order, holders))
    await asyncio.sleep(0)
    quitter = asyncio.create_task(take(lock, "quitter", 50.0, order, holders))
    patient = asyncio.create_task(take(lock, "patient", 1.0, order, holders))
    await asyncio.sleep(0)
    quitter.cancel()
    await asyncio.gather(holder, patient, quitter, return_exceptions=True)
    assert order == ["holder", "patient"]
    assert not lock.locked()


async def test_a_waiter_cancelled_as_it_is_handed_the_lock_passes_it_on():
    lock = PriorityLock()
    await lock.acquire()
    handed = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0)
    after = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0)

    lock.release()  # to `handed`, which is cancelled before it runs again
    handed.cancel()
    await asyncio.gather(handed, return_exceptions=True)

    assert await asyncio.wait_for(after, 1.0)
    assert lock.locked()
    lock.release()
    assert not lock.locked()


async def test_releasing_an_unheld_lock_is_an_error():
    with pytest.raises(RuntimeError):
        PriorityLock().release()
