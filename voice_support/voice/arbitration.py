"""One wake word, several satellites: which one is verified, and which one
answers.

A wake word heard by more than one satellite -- the same word, their runs
arriving within ``WINDOW`` seconds of the first -- is one utterance. The
satellite that heard it best answers, and the others are told
``answered_elsewhere``, most without being decoded. Best is how far the wake
word stands above the background (``levels``): how near the talker was, as
long as the audio is from before the satellite's gain control.

Every run of an utterance would otherwise queue for the one decoder, first
come first served, so the nearest satellite could wait behind every other
one. Instead a run is verified at once only if it heard the wake word better
than every run of its utterance still in the running; one that heard it
worse waits, because a better one's verdict will most likely decide. The
first run is verified at once: holding it for others that may never come
would cost every wake word in a home with one satellite. A clearer run that
arrives while it is being verified is verified at once too, without waiting
for it, and decides; one that arrives after a satellite was chosen answers
nothing. Arriving in an order that has nothing to do with distance, N
satellites start about 1 + 1/2 + ... + 1/N decodes rather than N.

Should the clearest turn out not to be the wake word (the verifier refuses
it), the next clearest still waiting is verified -- unless the one that
refused heard it clearly better (``STANDS``): then its refusal stands, and
none answers. A satellite farther off hears the command worse too.

Once the utterance is decided, a run still being verified is told at once
(``decided_elsewhere``) rather than when its own verification ends: the
clearer run's decode and encodes go ahead of its own (priority.py), so its
own verdict can come after the satellite's deadline, and it would no longer
change what the run is told.

Every wait ends by ``TURN_WAIT`` after the run arrived, inside Home
Assistant's own deadline for a verdict (2 s), past which it accepts the
detection unverified. A run still waiting for its turn then gives way, since
a clearer run being verified will answer; a run already accepted takes the
wake word, since nobody else has.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .protocol import normalize_wake_word

_LOGGER = logging.getLogger(__name__)

WINDOW = 1.0
"""How long after the first run another's for the same wake word is the same
utterance, in seconds."""

STANDS = 6.0
"""How much more clearly (dB above the background) a satellite that refused
the wake word must have heard it than the best of the rest for its refusal to
stand for all of them."""

TURN_WAIT = 1.5
"""How long after its run arrived a run may wait on the others, in seconds.
Home Assistant waits 2 s for a verdict before accepting without one."""

ANSWERED_ELSEWHERE = "answered_elsewhere"
"""The rejection reason for a satellite another one answers for."""

REFUSED_ELSEWHERE = "refused_elsewhere"
"""The rejection reason when a satellite that heard the wake word clearly
better refused it."""

FRAME = 320
"""20 ms at 16 kHz."""


def levels(pcm: bytes) -> tuple[float, float] | None:
    """The wake word and the background in ``pcm``, in dB of full scale: its
    loudest stretch (the 90th percentile of its 20 ms frames' levels) and its
    quietest (the 10th). None for too little audio."""
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float64) / 32768.0
    frames = len(samples) // FRAME
    if frames < 10:
        return None
    rms = np.sqrt(np.mean(samples[: frames * FRAME].reshape(frames, FRAME) ** 2, axis=1)) + 1e-9
    db = 20 * np.log10(rms)
    return float(np.percentile(db, 90)), float(np.percentile(db, 10))


def clarity(pcm: bytes) -> float | None:
    """How far the wake word in ``pcm`` stands above the background, in dB."""
    found = levels(pcm)
    return None if found is None else found[0] - found[1]


class State(Enum):
    WAITING = "waiting"
    """For its turn to be verified."""
    VERIFYING = "verifying"
    ACCEPTED = "accepted"
    """By the verifier; whether it answers is the utterance's decision."""
    REFUSED = "refused"
    """By the verifier."""
    LOST = "lost"
    """Told another satellite answers, without being verified."""
    GONE = "gone"
    """Its run ended before it was decided."""


ALIVE = (State.WAITING, State.VERIFYING, State.ACCEPTED)
"""Runs that may still answer."""


@dataclass
class Heard:
    """One run of an utterance."""

    key: str
    arrived: float
    clarity: float | None = None
    state: State = State.WAITING

    def rank(self) -> tuple[bool, float, float]:
        """Higher is nearer. Measured before unmeasured, then the earlier."""
        return (self.clarity is not None, self.clarity or 0.0, -self.arrived)

    def describe(self, first: float) -> str:
        level = "?" if self.clarity is None else f"{self.clarity:.1f} dB"
        offset = round((self.arrived - first) * 1000)
        return f"{self.key} {level}" + (f" +{offset} ms" if offset else "")


@dataclass
class Utterance:
    """A wake word, and the runs that heard it."""

    wake_word: str
    started: float
    heard: dict[str, Heard] = field(default_factory=dict)
    winner: str | None = None
    refused_by: str | None = None
    """The satellite whose refusal stands for all: it heard the wake word
    ``STANDS`` dB more clearly than the best of the rest."""
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)

    @property
    def decided(self) -> bool:
        return (self.winner is not None) or (self.refused_by is not None)

    def best(self, states: tuple[State, ...]) -> Heard | None:
        candidates = [h for h in self.heard.values() if h.state in states]
        return max(candidates, key=Heard.rank, default=None)

    def reason(self) -> str:
        """Why a run that does not answer doesn't."""
        return REFUSED_ELSEWHERE if self.refused_by is not None else ANSWERED_ELSEWHERE

    def describe(self) -> str:
        heard = sorted(self.heard.values(), key=lambda h: h.arrived)
        first, last = heard[0].arrived, heard[-1].arrived
        return (
            f"{len(heard)} satellites within {round((last - first) * 1000)} ms: "
            + ", ".join(h.describe(first) for h in heard)
        )


class Arbiter:
    """The utterances being heard, and whose turn it is.

    Every method runs on the event loop; nothing here is shared with a
    thread.
    """

    def __init__(
        self,
        window: float = WINDOW,
        turn_wait: float = TURN_WAIT,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window = window
        self.turn_wait = turn_wait
        self.clock = clock
        self._utterances: list[Utterance] = []
        self._notifying: set[asyncio.Task[None]] = set()

    def heard(self, key: str, wake_word: str, clarity: float | None) -> Utterance:
        """A run arrived for ``wake_word``: the utterance it is one of --
        another's arrived within the window, else its own."""
        now = self.clock()
        wake_word = normalize_wake_word(wake_word)
        horizon = max(self.window, self.turn_wait) * 4
        self._utterances = [u for u in self._utterances if now - u.started < horizon]
        utterance = next(
            (
                u
                for u in reversed(self._utterances)
                if u.wake_word == wake_word
                and now - u.started <= self.window
                and key not in u.heard
            ),
            None,
        )
        if utterance is None:
            utterance = Utterance(wake_word, now)
            self._utterances.append(utterance)
        utterance.heard[key] = Heard(key, now, clarity)
        return utterance

    async def turn(self, utterance: Utterance, key: str) -> bool:
        """Wait for this run's turn to be verified: at once when it heard
        the wake word better than every run still in the running, else when
        the ones that heard it better are refused. False: it will not be,
        because another satellite answers (or refused it for all) or the
        wait ran out."""
        heard = utterance.heard[key]

        def ready() -> bool:
            return utterance.decided or (utterance.best(ALIVE) is heard)

        async with utterance.changed:
            # A refusal from a satellite that heard it clearly better than
            # this one stands for this one too, however late it came.
            self._refusal_stands(utterance)
            try:
                async with asyncio.timeout(self._remaining(heard)):
                    await utterance.changed.wait_for(ready)
            except TimeoutError:
                pass
            if heard.state is not State.WAITING:
                # Left while it waited.
                return False
            if utterance.decided or not ready():
                heard.state = State.LOST
                utterance.changed.notify_all()
                return False
            heard.state = State.VERIFYING
            return True

    async def verdict(self, utterance: Utterance, key: str, accepted: bool) -> bool:
        """The verifier has said: whether this run answers."""
        heard = utterance.heard[key]
        async with utterance.changed:
            if heard.state is not State.VERIFYING:
                return False
            heard.state = State.ACCEPTED if accepted else State.REFUSED
            if not accepted:
                self._refusal_stands(utterance)
                utterance.changed.notify_all()
                return False

            def settled() -> bool:
                return utterance.decided or (utterance.best(ALIVE) is heard)

            # A clearer run arrived while this one was verified: it is being
            # verified too, or will be once its betters are refused, and its
            # verdict decides.
            utterance.changed.notify_all()
            try:
                async with asyncio.timeout(self._remaining(heard)):
                    await utterance.changed.wait_for(settled)
            except TimeoutError:
                pass
            if not utterance.decided:
                # The clearest, or the wait ran out with nobody chosen: this
                # one has the wake word and nobody else does yet.
                self._choose(utterance, heard)
            return utterance.winner == key

    async def decided_elsewhere(self, utterance: Utterance, key: str) -> None:
        """Return once the utterance is decided for another run: a satellite
        that heard the wake word better answers, or a refusal stands for
        all. This run's own verdict then changes nothing."""
        async with utterance.changed:
            await utterance.changed.wait_for(
                lambda: utterance.decided and utterance.winner != key
            )

    def concede(self, utterance: Utterance, key: str) -> None:
        """This run stops being verified: it was decided elsewhere."""
        heard = utterance.heard[key]
        if heard.state in ALIVE and utterance.winner != key:
            heard.state = State.LOST

    def leave(self, utterance: Utterance, key: str) -> None:
        """This run is over. One not yet decided drops out, and the turn
        passes on."""
        heard = utterance.heard.get(key)
        if (heard is None) or (heard.state not in ALIVE) or (utterance.winner == key):
            return
        heard.state = State.GONE
        # Called from a run's cleanup, which cannot wait for the lock.
        task = asyncio.ensure_future(self._notify(utterance))
        self._notifying.add(task)
        task.add_done_callback(self._notifying.discard)

    # ------------------------------------------------------------------

    def _remaining(self, heard: Heard) -> float:
        return max(0.0, self.turn_wait - (self.clock() - heard.arrived))

    def _choose(self, utterance: Utterance, heard: Heard) -> None:
        utterance.winner = heard.key
        utterance.changed.notify_all()
        if len(utterance.heard) > 1:
            _LOGGER.info(
                "%s: %s answers, of %s",
                utterance.wake_word,
                heard.key,
                utterance.describe(),
            )

    def _refusal_stands(self, utterance: Utterance) -> None:
        """Whether the clearest refusal stands for every run still alive."""
        if utterance.decided:
            return
        refused = utterance.best((State.REFUSED,))
        best = utterance.best(ALIVE)
        if (
            (refused is None)
            or (best is None)
            or (refused.clarity is None)
            or (best.clarity is None)
            or (refused.clarity - best.clarity < STANDS)
        ):
            return
        utterance.refused_by = refused.key
        utterance.changed.notify_all()
        _LOGGER.info(
            "%s: %s refused it, and heard it clearly best, of %s",
            utterance.wake_word,
            refused.key,
            utterance.describe(),
        )

    @staticmethod
    async def _notify(utterance: Utterance) -> None:
        async with utterance.changed:
            utterance.changed.notify_all()
