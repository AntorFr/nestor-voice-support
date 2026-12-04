"""The HTTP and websocket server Home Assistant talks to: ``/info``,
``/run``, and ``/health`` for the container check. No page and no settings.

Reading the audio and making sense of it are separate tasks on purpose. A
verification holds the decoder for roughly a tenth of a second while audio
keeps arriving, so the handler does nothing but drain the socket and
``_Run`` consumes the buffer behind it.

Every failure path accepts the detection -- an unparseable message, a decode
that raises or overruns -- because wrongly accepting costs one unwanted
command and wrongly refusing costs a device that no longer answers its name.
Only a verifier that ran and said no refuses -- or another satellite that
heard the same wake word better answering it (``arbitration.py``), which
leaves nobody unanswered.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from aiohttp import WSMsgType, web

from . import arbitration, priority, timing
from .arbitration import Arbiter
from .capture import Capture, CaptureStore
from .protocol import (
    API_VERSION,
    MAX_RUN_SECONDS,
    AppInfo,
    Error,
    RunStart,
    SttVadEnd,
    SttVadStart,
    WakeWordEnd,
    WakeWordRejected,
    bytes_to_ms,
    ms_to_bytes,
)
from .vad import (
    GAIN_WINDOW_MS,
    WAKE_SECONDS,
    Endpointer,
    for_silence_seconds,
    vad_gain,
)
from .verify import MoreAudio, Verdict, Verifier, VerifyRequest

_LOGGER = logging.getLogger(__name__)

MAX_RUN_BYTES = ms_to_bytes(MAX_RUN_SECONDS * 1000)

VERIFY_TIMEOUT = 5.0
"""How long one decode may take before the detection is accepted anyway."""

VERIFIER: web.AppKey[Verifier] = web.AppKey("verifier", Verifier)
NAME: web.AppKey[str] = web.AppKey("name", str)
VERSION: web.AppKey[str] = web.AppKey("version", str)
ARBITER: web.AppKey[Arbiter] = web.AppKey("arbiter", Arbiter)
CAPTURE: web.AppKey[CaptureStore | None] = web.AppKey("capture", CaptureStore)


def build_app(
    verifier: Verifier,
    name: str,
    version: str,
    arbiter: Arbiter | None = None,
    capture: CaptureStore | None = None,
) -> web.Application:
    """The aiohttp application, with ``verifier`` answering on it. Every
    run shares one ``arbiter``: several satellites hearing one wake word are
    runs that know nothing of each other. With ``capture``, the wake word
    audio of the wake words it keeps is written down once each run ends."""
    app = web.Application()
    app[VERIFIER] = verifier
    app[NAME] = name
    app[VERSION] = version
    app[ARBITER] = arbiter if arbiter is not None else Arbiter()
    app[CAPTURE] = capture
    app.add_routes(
        [
            web.get("/info", _info),
            web.get("/health", _health),
            web.get("/run", _run),
        ]
    )
    return app


async def _health(request: web.Request) -> web.Response:
    return web.Response(text="ok")


async def _info(request: web.Request) -> web.Response:
    verifier = request.app[VERIFIER]
    info = AppInfo(
        name=request.app[NAME],
        version=request.app[VERSION],
        wake_words=verifier.wake_words,
        max_run_ms=bytes_to_ms(MAX_RUN_BYTES),
        api_version=API_VERSION,
    )
    return web.json_response(info.to_json())


class _Audio:
    """The run's audio as it arrives, read by offset: one writer (the
    socket), one reader (the analysis). Past ``MAX_RUN_BYTES`` audio is
    dropped, which the reader sees as the run having run out."""

    def __init__(self, max_bytes: int = MAX_RUN_BYTES) -> None:
        self._buffer = bytearray()
        self._max_bytes = max_bytes
        self._changed = asyncio.Event()
        self.closed = False
        self.overflowed = False

    def __len__(self) -> int:
        return len(self._buffer)

    def feed(self, data: bytes) -> None:
        room = self._max_bytes - len(self._buffer)
        if room <= 0:
            self.overflowed = True
        else:
            self._buffer.extend(data[:room])
            self.overflowed = self.overflowed or len(data) > room
        self._changed.set()

    def close(self) -> None:
        """No more audio is coming."""
        self.closed = True
        self._changed.set()

    @property
    def _done(self) -> bool:
        return self.closed or self.overflowed

    def data(self, start: int = 0, end: int | None = None) -> bytes:
        return bytes(self._buffer[start:end])

    async def wait_for(self, num_bytes: int) -> bool:
        """Wait until this much has arrived. False if it never will."""
        while True:
            if len(self._buffer) >= num_bytes:
                return True
            if self._done:
                return False
            self._changed.clear()
            if len(self._buffer) >= num_bytes or self._done:
                continue
            await self._changed.wait()

    async def wait_beyond(self, offset: int) -> bytes:
        """Whatever has arrived past ``offset``, waiting for it. Empty at
        the end of the run."""
        if await self.wait_for(offset + 1):
            return self.data(offset)
        return b""


async def _run(request: web.Request) -> web.WebSocketResponse:
    """One interaction, from the satellite's first audio to its last.

    One run per connection: audio frames have nowhere to put a run id, so
    sharing one would mean tagging every chunk of every satellite's audio.

    Reading and analysing are two tasks, and the first to finish ends the
    run -- the analysis because it has said everything, the reader because
    Home Assistant hung up and there is nobody left to say it to.
    """
    websocket = web.WebSocketResponse()
    await websocket.prepare(request)

    run = _Run(request.app[VERIFIER], websocket, request.app[ARBITER])
    reader = asyncio.create_task(run.drain(), name="voice-run-read")
    analysis = asyncio.create_task(run.analyse(), name="voice-run-analyse")

    try:
        await asyncio.wait({reader, analysis}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        run.audio.close()
        run.give_up()
        for task in (reader, analysis):
            task.cancel()
        await asyncio.gather(reader, analysis, return_exceptions=True)
        await websocket.close()

    if (capture := request.app[CAPTURE]) is not None:
        await _keep(capture, run)

    return websocket


async def _keep(capture: CaptureStore, run: _Run) -> None:
    """Write the run's wake word audio down, if it is one to keep. After
    the websocket is closed, so Home Assistant never waits on the disk, and
    never fatal: a clip lost is a clip lost, not a run that failed."""
    start = run.start
    if (start is None) or not capture.wants(start.wake_word_phrase):
        return
    assert start.wake_word_phrase is not None
    clip = Capture(
        wake_word_phrase=start.wake_word_phrase,
        satellite_id=start.satellite_id,
        wake_word_audio_ms=start.wake_word_audio_ms,
        outcome=run.outcome or "undecided",
        reason=run.outcome_reason,
        pcm=run.audio.data(),
        judge=None if run.verdict is None else run.verdict.detail or None,
    )
    try:
        await asyncio.to_thread(capture.save, clip)
    except Exception:  # pylint: disable=broad-except
        _LOGGER.exception("%s: could not keep the wake word audio", start.satellite_id)


class _Run:
    """One interaction: verify the wake word, then find the command's end."""

    def __init__(
        self,
        verifier: Verifier,
        websocket: web.WebSocketResponse,
        arbiter: Arbiter | None = None,
    ) -> None:
        self.verifier = verifier
        self.websocket = websocket
        self.arbiter = arbiter if arbiter is not None else Arbiter()
        self.audio = _Audio()
        self.start: RunStart | None = None
        self._started = asyncio.Event()
        self._abandoned = False
        self._verifying_since: float | None = None
        self.outcome: str | None = None
        """What Home Assistant was told of the wake word: ``accepted`` or
        ``rejected``; None until it was told."""
        self.outcome_reason: str | None = None
        self.verdict: Verdict | None = None
        """The verifier's own verdict, when it gave one."""

    def begin(self, start: RunStart) -> None:
        if self.start is not None:
            _LOGGER.warning("Ignoring a second run-start")
            return
        self.start = start
        if start.wake_word_phrase is not None:
            self._verifying_since = time.monotonic()
        self._started.set()

    async def drain(self) -> None:
        """Read the socket into the buffer and nothing else: whatever the
        analysis is busy with, audio keeps arriving."""
        async for message in self.websocket:
            if message.type == WSMsgType.BINARY:
                self.audio.feed(message.data)
                continue
            if message.type != WSMsgType.TEXT:
                continue

            try:
                event: dict[str, Any] = json.loads(message.data)
            except ValueError:
                _LOGGER.warning("Ignoring unparseable message")
                continue

            event_type = event.get("type")
            if event_type == "run-start":
                try:
                    self.begin(RunStart.from_json(event))
                except (KeyError, TypeError, ValueError) as err:
                    _LOGGER.warning("Bad run-start: %s", err)
                    await self.send(Error("bad_request", str(err)))
                    return
            elif event_type == "audio-end":
                self.audio.close()

    def give_up(self) -> None:
        """The socket is gone; stop waiting for a run that never started.

        One that did start is left to finish what it was saying, with the
        audio closed behind it so nothing it waits on can hang.
        """
        if self.start is None:
            self._abandoned = True
        elif self._verifying_since is not None:
            _LOGGER.info(
                "%s: %s: run ended before verdict (%.0f ms)",
                self.start.satellite_id or "unknown satellite",
                self.start.wake_word_phrase,
                (time.monotonic() - self._verifying_since) * 1000,
            )
        self._started.set()

    async def send(self, event: Any) -> None:
        if not self.websocket.closed:
            await self.websocket.send_json(event.to_json())
            if isinstance(event, (WakeWordEnd, WakeWordRejected)):
                self._verifying_since = None
            if isinstance(event, WakeWordEnd):
                self.outcome = "accepted"
            elif isinstance(event, WakeWordRejected):
                self.outcome, self.outcome_reason = "rejected", event.reason

    async def analyse(self) -> None:
        await self._started.wait()
        if (self.start is None) or self._abandoned:
            return

        timing.satellite_id.set(self.start.satellite_id or "unknown satellite")
        try:
            if not await self._wake_word(self.start):
                return
            await self._endpoint(self.start)
        except asyncio.CancelledError:
            raise
        except Exception:  # pylint: disable=broad-except
            _LOGGER.exception("%s: run failed", timing.satellite_id.get())
            await self.send(Error("internal", "the run could not be analysed"))

    # ------------------------------------------------------------------

    async def _wake_word(self, start: RunStart) -> bool:
        """Judge the detection. False when it was refused and the run ends."""
        phrase = start.wake_word_phrase
        if phrase is None:
            # A button press, or a satellite that starts at speech-to-text.
            return True

        if not self.verifier.knows(phrase):
            # Said at once, rather than leaving Home Assistant to sit out its
            # deadline before falling back to exactly this.
            await self.send(WakeWordEnd(phrase, start.wake_word_audio_ms))
            return True

        satellite = timing.satellite_id.get()
        began = time.monotonic()
        # Other satellites may have heard the same wake word: the one that
        # heard it best is verified first, and the rest only if it is not
        # the wake word after all (arbitration.py).
        key = start.satellite_id or f"run {id(self):x}"
        clarity = await self._clarity(start)
        utterance = self.arbiter.heard(key, phrase, clarity)
        if clarity is not None:
            # Verified beside another satellite, the one that heard it better
            # goes first at the decoder and at Parakeet (priority.py).
            priority.urgency.set(clarity)
        try:
            with timing.measure("waiting for its turn"):
                turn = await self.arbiter.turn(utterance, key)
            if not turn:
                await self.send(WakeWordRejected(phrase, utterance.reason()))
                if self._verifying_since is None:
                    _LOGGER.info(
                        "%s: %s: rejected (%s) without a decode (%.0f ms); %s",
                        satellite,
                        phrase,
                        utterance.reason(),
                        (time.monotonic() - began) * 1000,
                        utterance.describe(),
                    )
                return False

            request = VerifyRequest(
                wake_word_phrase=phrase,
                satellite_id=start.satellite_id,
                wake_word_audio_ms=start.wake_word_audio_ms,
            )
            verdict = await self._judge_unless_decided(utterance, key, request)
            self.verdict = verdict
            if verdict is None:
                # Another satellite answers, or refused it for all, while
                # this one was still being verified.
                self.arbiter.concede(utterance, key)
                await self.send(WakeWordRejected(phrase, utterance.reason()))
                if self._verifying_since is None:
                    _LOGGER.info(
                        "%s: %s: rejected (%s) while being verified (%.0f ms); %s",
                        satellite,
                        phrase,
                        utterance.reason(),
                        (time.monotonic() - began) * 1000,
                        utterance.describe(),
                    )
                return False
            answers = await self.arbiter.verdict(utterance, key, verdict.accepted)
        finally:
            self.arbiter.leave(utterance, key)

        if not verdict.accepted:
            await self.send(WakeWordRejected(phrase, verdict.reason))
        elif answers:
            await self.send(
                WakeWordEnd(
                    phrase,
                    start.wake_word_audio_ms
                    if verdict.wake_word_audio_ms is None
                    else verdict.wake_word_audio_ms,
                )
            )
        else:
            await self.send(WakeWordRejected(phrase, utterance.reason()))
        if self._verifying_since is not None:
            return False

        reason = verdict.reason
        if (reason is not None) and (not verdict.accepted) and verdict.confusable:
            reason = f"{reason}: '{verdict.confusable}'"
        if verdict.accepted and not answers:
            reason = utterance.reason()
        _LOGGER.info(
            "%s: %s: %s%s (%.0f ms)",
            satellite,
            phrase,
            "accepted"
            if (verdict.accepted and answers)
            else "accepted, then rejected"
            if verdict.accepted
            else "rejected",
            "" if reason is None else f" ({reason})",
            (time.monotonic() - began) * 1000,
        )
        if verdict.detail:
            _LOGGER.debug("%s: %s: %s", satellite, phrase, verdict.detail)
        return verdict.accepted and answers

    async def _clarity(self, start: RunStart) -> float | None:
        """How far this satellite heard the wake word above its background,
        on the audio up to the detection. None when it did not say where
        that is."""
        split = ms_to_bytes(start.wake_word_audio_ms)
        if split <= 0:
            return None
        with timing.measure("measuring the wake word"):
            await self.audio.wait_for(split)
            return arbitration.clarity(self.audio.data(0, split))

    async def _judge_unless_decided(
        self, utterance: arbitration.Utterance, key: str, request: VerifyRequest
    ) -> Verdict | None:
        """The verifier's verdict, or None when the utterance is decided for
        another satellite first.

        A satellite that heard the wake word worse than one that arrived
        after it is decoded after that one (priority.py), and its own verdict
        could then come after its deadline for one, though by then it can
        only be told another satellite answers. On a Home Assistant Green
        that happened to the farther of two satellites three times in nine:
        the nearer one answered in 1.4 s, and the farther one, still waiting
        to be placed by Parakeet, gave up at 2 s with its ring red.
        """
        judging = asyncio.ensure_future(self._judge(request))
        elsewhere = asyncio.ensure_future(self.arbiter.decided_elsewhere(utterance, key))
        try:
            await asyncio.wait({judging, elsewhere}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # Work of its own that has not reached the decoder or Parakeet
            # yet is dropped (wake_kaldi.py); work that has, finishes.
            for task in (judging, elsewhere):
                if not task.done():
                    task.cancel()
            await asyncio.gather(judging, elsewhere, return_exceptions=True)
        if judging.cancelled():
            return None
        return judging.result()

    async def _judge(self, request: VerifyRequest) -> Verdict:
        """Run the verifier over as much of the run as it asks to see.

        One that raises or hangs is a broken verifier, not evidence about
        the audio: refusing on its behalf would silence the satellite.
        """
        wanted = ms_to_bytes(request.wake_word_audio_ms)
        if wanted <= 0:
            # A detection that did not say how long it was: the window is
            # everything there is, so wait for the run to end.
            wanted = MAX_RUN_BYTES
        with timing.measure("waiting for wake word audio"):
            final = not await self.audio.wait_for(wanted)

        while True:
            pcm = self.audio.data()
            try:
                async with asyncio.timeout(VERIFY_TIMEOUT):
                    answer = await self.verifier.verify(request, pcm, final)
            except TimeoutError:
                _LOGGER.warning(
                    "%s: verification timed out after %.1fs; accepting",
                    timing.satellite_id.get(),
                    VERIFY_TIMEOUT,
                )
                return Verdict(accepted=True, reason="timeout")
            except Exception:  # pylint: disable=broad-except
                _LOGGER.exception("%s: verification failed; accepting", timing.satellite_id.get())
                return Verdict(accepted=True, reason="error")

            if isinstance(answer, Verdict):
                return answer
            if final:
                # It asked for audio that is not coming; take the safe
                # reading rather than inventing a refusal.
                return Verdict(accepted=True, reason="no_more_audio")

            # It wants to hear further into the run: wait for that much more.
            wanted = len(pcm) + ms_to_bytes(answer.ms)
            with timing.measure("waiting for more wake word audio"):
                final = not await self.audio.wait_for(wanted)

    async def _endpoint(self, start: RunStart) -> None:
        """Say where speech begins and where the command ends."""
        if start.silence_seconds is None:
            return

        split = ms_to_bytes(start.wake_word_audio_ms)
        split_ms = bytes_to_ms(split)
        head = ms_to_bytes(GAIN_WINDOW_MS)
        await self.audio.wait_for(split + head)
        # The wake word, not the whole pre-roll: what is further back than
        # this sets neither the level nor what Silero carries over.
        wake = self.audio.data(max(0, split - ms_to_bytes(WAKE_SECONDS * 1000)), split)
        command = self.audio.data(split, split + head)
        silence_seconds = start.silence_seconds

        def endpointer_for() -> tuple[Endpointer, float, float]:
            # The wake word and the command are not always at the same level
            # -- one said into the microphone and the other from across the
            # room -- and a command too quiet to be called speech is one that
            # never ends.
            wake_gain = vad_gain(wake)
            command_gain = vad_gain(command)
            endpointer = Endpointer(
                for_silence_seconds(silence_seconds),
                gain=max(wake_gain, command_gain),
                warm=wake,
            )
            return endpointer, wake_gain, command_gain

        # Off the event loop, as is everything the endpointer does below:
        # this run's detectors are made and warmed on the wake word, and the
        # audio that piled up while it was verified is judged in one go.
        # That is about 0.2 s of a Green's CPU when idle and was 0.7 s beside
        # another satellite's Parakeet encode, in which the app, on the loop,
        # told no other satellite anything: the one that heard the wake word
        # worse was told another answered only after its 2 s were up.
        endpointer, wake_gain, command_gain = await asyncio.to_thread(endpointer_for)
        _LOGGER.debug(
            "%s: endpointing from %d ms (gain %.1f, from wake %.1f and command"
            " %.1f; %.2fs of silence ends it)",
            timing.satellite_id.get(),
            split_ms,
            endpointer.gain,
            wake_gain,
            command_gain,
            endpointer.settings.silence_seconds,
        )

        offset = split
        spoke = False
        while True:
            chunk = await self.audio.wait_beyond(offset)
            if not chunk:
                break
            offset += len(chunk)
            ended = await asyncio.to_thread(endpointer.process, chunk)

            if (not spoke) and (endpointer.speech_started_at is not None):
                spoke = True
                await self.send(
                    SttVadStart(split_ms + round(endpointer.speech_started_at * 1000))
                )
            if ended:
                assert endpointer.ended_at is not None
                _LOGGER.info(
                    "%s: command ended after %.2fs (%s)",
                    timing.satellite_id.get(),
                    endpointer.ended_at,
                    endpointer.reason,
                )
                await self.send(
                    SttVadEnd(split_ms + round(endpointer.ended_at * 1000))
                )
                return

        if self.audio.overflowed:
            # The ceiling is the app's: Home Assistant is told where the
            # boundary is, and why is written down here.
            _LOGGER.info(
                "%s: run reached max_run_ms (%d ms); ending the command there",
                timing.satellite_id.get(),
                bytes_to_ms(MAX_RUN_BYTES),
            )
            await self.send(SttVadEnd(bytes_to_ms(len(self.audio))))
            return

        _LOGGER.debug("%s: stopped streaming after %.2fs", timing.satellite_id.get(), endpointer.elapsed)
