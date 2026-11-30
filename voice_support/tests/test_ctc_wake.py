"""Parakeet one call at a time, including when Home Assistant hangs up on a
run while its call is in a thread.

The model itself is scripted: what is tested is who holds it when.
"""

import asyncio
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice import ctc_wake  # noqa: E402

THREAD_SECONDS = 0.3


class Model:
    """Records how many calls are in the model at once, and which ran."""

    def __init__(self):
        self._guard = threading.Lock()
        self.inside = 0
        self.most_inside = 0
        self.ran = []

    def call(self, name):
        with self._guard:
            self.inside += 1
            self.most_inside = max(self.most_inside, self.inside)
        time.sleep(THREAD_SECONDS)
        with self._guard:
            self.inside -= 1
        self.ran.append(name)
        return (1.0, name)


def ctc(monkeypatch, model):
    """A CtcWake that knows "okay_nabu" and places with ``model``."""
    monkeypatch.setattr(ctc_wake, "release_memory", lambda: None)
    wake = ctc_wake.CtcWake(model=None, wake_words={})
    wake._placers = {"okay_nabu": None}
    wake.wake_words = {"okay_nabu": None}
    monkeypatch.setattr(wake, "_place", lambda placer, w, pcm, start, end: model.call(pcm))
    return wake


async def test_a_run_hung_up_on_keeps_the_model_until_its_thread_is_done(monkeypatch):
    model = Model()
    wake = ctc(monkeypatch, model)

    first = asyncio.create_task(wake.place("okay_nabu", "first", None, 1.0))
    while not model.inside:
        await asyncio.sleep(0.01)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)

    assert await wake.place("okay_nabu", "second", None, 1.0) == (1.0, "second")
    assert model.most_inside == 1
    assert model.ran == ["first", "second"]


async def test_a_run_hung_up_on_before_it_got_the_model_never_uses_it(monkeypatch):
    model = Model()
    wake = ctc(monkeypatch, model)

    holding = asyncio.create_task(wake.place("okay_nabu", "holding", None, 1.0))
    while not model.inside:
        await asyncio.sleep(0.01)
    waiting = asyncio.create_task(wake.place("okay_nabu", "waiting", None, 1.0))
    await asyncio.sleep(0.05)
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)

    assert await holding == (1.0, "holding")
    await asyncio.sleep(THREAD_SECONDS + 0.1)
    assert model.ran == ["holding"]
    assert not wake._working
