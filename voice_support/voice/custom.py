"""Custom wake words: announced to Home Assistant, accepted without a judge.

The bundled verifier only knows the wake words its acoustic model can
pronounce, in English. A satellite running a custom model (another
language, another phrase) is left alone by Home Assistant unless the app
announces that wake word in ``/info``: Home Assistant asks for wake word
audio only when every active wake word on the satellite is announced.

Announcing one is what makes the satellite send the audio from just before
it woke up, and that audio is what a training set needs. Until a model is
there to judge it, a custom wake word is accepted as the satellite reported
it, exactly as it would be without the app -- but the run still goes
through arbitration (the satellite that heard it best answers) and
endpointing, and it can be captured (``capture.py``).

``CompositeVerifier`` puts this beside the bundled verifier, so that one
app verifies the stock wake words and handles the custom ones.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

from .protocol import WakeWordInfo, normalize_wake_word
from .verify import MoreAudio, NoVerifier, Verdict, Verifier, VerifyRequest

_LOGGER = logging.getLogger(__name__)

ACCEPTED_UNJUDGED = "unjudged"
"""The reason given for a custom wake word accepted without a model."""


def parse_wake_words(phrases: Iterable[str]) -> list[WakeWordInfo]:
    """Wake words from the phrases the satellites report, in order, once each.

    The id is the normalized phrase: that is the spelling Home Assistant
    compares the satellite's own phrase against, so the phrase in the
    satellite's model manifest (``wake_word`` in its JSON) is the one to give.
    """
    seen: set[str] = set()
    words: list[WakeWordInfo] = []
    for phrase in phrases:
        phrase = phrase.strip()
        wake_id = normalize_wake_word(phrase)
        if (not wake_id) or (wake_id in seen):
            continue
        seen.add(wake_id)
        words.append(WakeWordInfo(id=wake_id, phrase=phrase))
    return words


class CustomVerifier(Verifier):
    """Announces custom wake words and accepts every detection of them."""

    def __init__(self, wake_words: list[WakeWordInfo]) -> None:
        self._wake_words = list(wake_words)

    @property
    def wake_words(self) -> list[WakeWordInfo]:
        return list(self._wake_words)

    async def verify(
        self, request: VerifyRequest, pcm: bytes, final: bool
    ) -> Verdict | MoreAudio:
        return Verdict(accepted=True, reason=ACCEPTED_UNJUDGED)


class CompositeVerifier(Verifier):
    """Several verifiers behind one: each wake word goes to the first one
    that knows it.

    A verifier that fails to start is dropped on its own, with the others
    kept: the stock wake words going unverified is no reason to stop
    announcing the custom ones, nor the other way round.
    """

    def __init__(self, verifiers: list[Verifier]) -> None:
        self._verifiers = [v for v in verifiers if not isinstance(v, NoVerifier)]

    @property
    def wake_words(self) -> list[WakeWordInfo]:
        seen: set[str] = set()
        words: list[WakeWordInfo] = []
        for verifier in self._verifiers:
            for word in verifier.wake_words:
                wake_id = normalize_wake_word(word.id)
                if wake_id in seen:
                    continue
                seen.add(wake_id)
                words.append(word)
        return words

    def _for(self, wake_word: str) -> Verifier | None:
        for verifier in self._verifiers:
            if verifier.knows(wake_word):
                return verifier
        return None

    async def start(self) -> None:
        started: list[Verifier] = []
        for verifier in self._verifiers:
            try:
                await verifier.start()
            except Exception:  # pylint: disable=broad-except
                _LOGGER.exception(
                    "%s failed to start; its wake words will not be verified",
                    type(verifier).__name__,
                )
                continue
            started.append(verifier)
        self._verifiers = started

    async def stop(self) -> None:
        for verifier in self._verifiers:
            try:
                await verifier.stop()
            except Exception:  # pylint: disable=broad-except
                _LOGGER.exception("%s failed to stop", type(verifier).__name__)

    async def verify(
        self, request: VerifyRequest, pcm: bytes, final: bool
    ) -> Verdict | MoreAudio:
        verifier = self._for(request.wake_word_phrase)
        if verifier is None:
            # The server only asks about wake words this knows; accepting is
            # what every other path that cannot judge does.
            return Verdict(accepted=True, reason="unknown_wake_word")
        return await verifier.verify(request, pcm, final)

    def attach_ctc(self, ctc: object) -> None:
        for verifier in self._verifiers:
            verifier.attach_ctc(ctc)
