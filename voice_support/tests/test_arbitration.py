"""One wake word, several satellites: the clearest is verified first, and the
one that heard it best answers."""

import asyncio
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice.arbitration import (  # noqa: E402
    ANSWERED_ELSEWHERE,
    REFUSED_ELSEWHERE,
    Arbiter,
    State,
    clarity,
    levels,
)


class Clock:
    """Arrival times the test sets. Waits still run on the event loop's own
    clock, so a test of them keeps ``turn_wait`` short."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


async def settle() -> None:
    """Let every waiting run see what just changed."""
    for _ in range(5):
        await asyncio.sleep(0)


async def test_alone_it_is_verified_and_answers_at_once():
    arbiter = Arbiter(clock=Clock())
    utterance = arbiter.heard("kitchen", "okay nabu", 12.0)
    assert await arbiter.turn(utterance, "kitchen")
    assert await arbiter.verdict(utterance, "kitchen", True)
    assert utterance.winner == "kitchen"


async def test_alone_and_refused_it_answers_nothing():
    arbiter = Arbiter(clock=Clock())
    utterance = arbiter.heard("kitchen", "okay nabu", 12.0)
    assert await arbiter.turn(utterance, "kitchen")
    assert not await arbiter.verdict(utterance, "kitchen", False)
    assert utterance.winner is None


async def test_a_clearer_run_starts_at_once_and_a_less_clear_one_waits():
    """Arriving hall (8 dB), office (15), den (12), kitchen (21.5): hall,
    office and kitchen each heard it better than every run before them and
    start at once; den heard it worse than office, waits, and is never
    decoded."""
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    utterance = arbiter.heard("hall", "okay nabu", 8.0)
    assert await arbiter.turn(utterance, "hall")
    clock.now += 0.05
    arbiter.heard("office", "okay nabu", 15.0)
    assert await asyncio.wait_for(arbiter.turn(utterance, "office"), 1)  # not behind hall
    clock.now += 0.05
    arbiter.heard("den", "okay nabu", 12.0)
    den = asyncio.ensure_future(arbiter.turn(utterance, "den"))
    clock.now += 0.05
    arbiter.heard("kitchen", "okay nabu", 21.5)
    assert await asyncio.wait_for(arbiter.turn(utterance, "kitchen"), 1)
    await settle()
    assert not den.done()

    hall = asyncio.ensure_future(arbiter.verdict(utterance, "hall", True))
    office = asyncio.ensure_future(arbiter.verdict(utterance, "office", True))
    await settle()
    assert not hall.done() and not office.done()  # kitchen's verdict decides
    assert await arbiter.verdict(utterance, "kitchen", True)
    assert not await hall
    assert not await office
    assert not await den
    assert utterance.heard["den"].state is State.LOST
    assert utterance.reason() == ANSWERED_ELSEWHERE


async def test_a_less_clear_run_is_verified_once_the_clearer_is_refused():
    arbiter = Arbiter(clock=Clock())
    utterance = arbiter.heard("kitchen", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "kitchen")
    arbiter.heard("office", "okay nabu", 16.0)
    office = asyncio.ensure_future(arbiter.turn(utterance, "office"))
    await settle()
    assert not office.done()

    assert not await arbiter.verdict(utterance, "kitchen", False)  # 4 dB: doesn't stand
    assert await asyncio.wait_for(office, 1)
    assert await arbiter.verdict(utterance, "office", True)


async def test_a_clearer_run_arriving_during_verification_decides():
    for clearer_accepts in (True, False):
        clock = Clock()
        arbiter = Arbiter(clock=clock)
        utterance = arbiter.heard("office", "okay nabu", 16.0)
        assert await arbiter.turn(utterance, "office")
        clock.now += 0.2
        arbiter.heard("kitchen", "okay nabu", 20.0)
        kitchen = asyncio.ensure_future(arbiter.turn(utterance, "kitchen"))

        office = asyncio.ensure_future(arbiter.verdict(utterance, "office", True))
        await settle()
        assert not office.done()  # kitchen heard it better: its verdict decides
        assert await kitchen

        kitchen_answers = await arbiter.verdict(utterance, "kitchen", clearer_accepts)
        assert kitchen_answers is clearer_accepts
        # Refused, but only 4 dB clearer: office answers instead.
        assert await office is not clearer_accepts


async def test_one_still_being_verified_hears_as_soon_as_a_clearer_one_answers():
    """Office arrived first and is still being verified when kitchen, which
    heard it better, is accepted: office need not wait for its own verdict
    to be told."""
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    utterance = arbiter.heard("office", "okay nabu", 16.0)
    assert await arbiter.turn(utterance, "office")
    clock.now += 0.05
    arbiter.heard("kitchen", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "kitchen")

    office_decided = asyncio.ensure_future(arbiter.decided_elsewhere(utterance, "office"))
    kitchen_decided = asyncio.ensure_future(arbiter.decided_elsewhere(utterance, "kitchen"))
    await settle()
    assert not office_decided.done()

    assert await arbiter.verdict(utterance, "kitchen", True)
    await asyncio.wait_for(office_decided, 1)
    await settle()
    assert not kitchen_decided.done()  # it answers: nothing was decided elsewhere
    kitchen_decided.cancel()

    arbiter.concede(utterance, "office")
    assert utterance.heard["office"].state is State.LOST
    assert utterance.reason() == ANSWERED_ELSEWHERE


async def test_one_still_being_verified_hears_as_soon_as_a_refusal_stands():
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    utterance = arbiter.heard("hall", "okay nabu", 8.0)
    assert await arbiter.turn(utterance, "hall")
    arbiter.heard("office", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "office")
    hall_decided = asyncio.ensure_future(arbiter.decided_elsewhere(utterance, "hall"))

    assert not await arbiter.verdict(utterance, "office", False)
    await asyncio.wait_for(hall_decided, 1)
    assert utterance.reason() == REFUSED_ELSEWHERE


async def test_the_refusal_of_one_that_heard_it_clearly_better_stands():
    """The one beside the talker said no: one in the next room, hearing it
    12 dB worse, doesn't answer instead -- it would hear the command worse
    too. Neither does one that arrives later."""
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    utterance = arbiter.heard("office", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "office")
    arbiter.heard("kitchen", "okay nabu", 8.0)
    kitchen = asyncio.ensure_future(arbiter.turn(utterance, "kitchen"))

    assert not await arbiter.verdict(utterance, "office", False)
    assert not await kitchen
    assert utterance.refused_by == "office"
    assert utterance.reason() == REFUSED_ELSEWHERE

    clock.now += 0.3
    assert arbiter.heard("hall", "okay nabu", 10.0) is utterance
    assert not await arbiter.turn(utterance, "hall")


async def test_a_refusal_also_stands_for_one_that_arrives_after_it():
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    utterance = arbiter.heard("office", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "office")
    assert not await arbiter.verdict(utterance, "office", False)
    assert utterance.refused_by is None  # nobody else had heard it yet

    clock.now += 0.3
    arbiter.heard("kitchen", "okay nabu", 8.0)
    assert not await arbiter.turn(utterance, "kitchen")
    assert utterance.refused_by == "office"


async def test_another_wake_word_or_after_the_window_is_its_own():
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    first = arbiter.heard("kitchen", "okay nabu", 10.0)
    assert arbiter.heard("office", "hey jarvis", 10.0) is not first
    assert arbiter.heard("office", "okay_nabu", 10.0) is first  # spelled either way
    assert arbiter.heard("kitchen", "okay nabu", 10.0) is not first  # said again
    clock.now += 1.5
    later = arbiter.heard("hall", "okay nabu", 10.0)
    assert later is not first
    assert await arbiter.turn(later, "hall")


async def test_one_heard_after_the_choice_answers_nothing():
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    utterance = arbiter.heard("kitchen", "okay nabu", 8.0)
    assert await arbiter.turn(utterance, "kitchen")
    assert await arbiter.verdict(utterance, "kitchen", True)
    clock.now += 0.4
    assert arbiter.heard("office", "okay nabu", 30.0) is utterance  # nearer, too late
    assert not await arbiter.turn(utterance, "office")


async def test_leaving_hands_the_turn_on():
    arbiter = Arbiter(clock=Clock())
    utterance = arbiter.heard("kitchen", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "kitchen")
    arbiter.heard("office", "okay nabu", 8.0)
    office = asyncio.ensure_future(arbiter.turn(utterance, "office"))
    await settle()
    assert not office.done()

    arbiter.leave(utterance, "kitchen")  # Home Assistant hung up on it
    assert await asyncio.wait_for(office, 1)
    assert await arbiter.verdict(utterance, "office", True)
    assert utterance.heard["kitchen"].state is State.GONE


async def test_leaving_after_answering_changes_nothing():
    arbiter = Arbiter(clock=Clock())
    utterance = arbiter.heard("kitchen", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "kitchen")
    assert await arbiter.verdict(utterance, "kitchen", True)
    arbiter.leave(utterance, "kitchen")
    assert utterance.winner == "kitchen"
    assert utterance.heard["kitchen"].state is State.ACCEPTED


async def test_a_run_that_waits_too_long_for_its_turn_gives_way():
    """The run being verified will answer: Home Assistant would otherwise
    accept this one unverified at its own deadline."""
    arbiter = Arbiter(clock=Clock(), turn_wait=0.05)
    utterance = arbiter.heard("kitchen", "okay nabu", 20.0)
    assert await arbiter.turn(utterance, "kitchen")  # and never comes back
    arbiter.heard("office", "okay nabu", 8.0)
    assert not await asyncio.wait_for(arbiter.turn(utterance, "office"), 1)
    assert utterance.heard["office"].state is State.LOST


async def test_an_accepted_run_that_waits_too_long_takes_it():
    """Nobody else has the wake word yet; a clearer one's verdict that never
    comes must not leave it unanswered."""
    arbiter = Arbiter(clock=Clock(), turn_wait=0.05)
    utterance = arbiter.heard("office", "okay nabu", 8.0)
    assert await arbiter.turn(utterance, "office")
    arbiter.heard("kitchen", "okay nabu", 20.0)
    kitchen = asyncio.ensure_future(arbiter.turn(utterance, "kitchen"))

    assert await asyncio.wait_for(arbiter.verdict(utterance, "office", True), 1)
    assert await kitchen
    assert not await arbiter.verdict(utterance, "kitchen", True)  # too late
    assert utterance.winner == "office"


async def test_measured_before_unmeasured_then_the_earlier():
    clock = Clock()
    arbiter = Arbiter(clock=clock)
    utterance = arbiter.heard("first", "okay nabu", None)
    assert await arbiter.turn(utterance, "first")
    clock.now += 0.1
    arbiter.heard("unmeasured", "okay nabu", None)
    clock.now += 0.1
    arbiter.heard("measured", "okay nabu", 2.0)
    unmeasured = asyncio.ensure_future(arbiter.turn(utterance, "unmeasured"))
    measured = asyncio.ensure_future(arbiter.turn(utterance, "measured"))

    assert not await arbiter.verdict(utterance, "first", False)
    await settle()
    assert measured.done() and not unmeasured.done()
    assert await measured
    assert await arbiter.verdict(utterance, "measured", True)
    assert not await unmeasured


def test_levels_say_how_far_the_wake_word_stands_above_the_background():
    rng = np.random.default_rng(1)
    rate = 16000
    noise = rng.normal(0, 0.003, int(1.5 * rate))
    word = np.zeros_like(noise)
    word[int(0.6 * rate) :] = 0.2 * np.sin(
        np.arange(int(0.9 * rate)) * 2 * np.pi * 200 / rate
    )

    def pcm(gain):
        return (np.clip(noise + gain * word, -1, 1) * 32767).astype("<i2").tobytes()

    near, far = levels(pcm(1.0)), levels(pcm(0.1))
    assert near[0] - near[1] > far[0] - far[1] + 15  # 20 dB nearer
    assert clarity(pcm(1.0)) > clarity(pcm(0.1)) + 15
    assert levels(b"\x00\x00" * 100) is None
    assert clarity(b"") is None
