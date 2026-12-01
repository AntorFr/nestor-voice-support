"""Verifying a wake word with the vendored Kaldi decoder.

The detector on the device is a small streaming classifier. This re-decodes
the window it fired on against explicit grammars -- the wake phrase, free
background speech, the phrase minus its last word, and the phrase's known
confusables -- and accepts only when the phrase beats background on its
prefix and on its last word, and no confusable beats it by much. Those are
three separate decisions, and they fail separately: "okay now" loses on the
last word, "okay naruto" loses on the confusable margin.

The same decode aligns the phrase, so it also says where the wake word ends.
That is a better boundary for speech-to-text than the detection itself,
which is only where a threshold was crossed; Parakeet's CTC head, once it is
loaded (``ctc_wake``), places it better still, and gives a second opinion on
a `prefix` or `last` refusal.

What Parakeet reads does not depend on Kaldi's answer -- the second opinion's
window ends at the detection, and placement reads from a fixed distance
before it -- so its encoder runs beside the Kaldi decode rather than after it,
and only the scoring waits for the verdict. On a Home Assistant Green that
took an accepted wake word from a median 999 ms to 752 ms, and one refused
then overturned from 1334 ms to 827 ms. Work the verdict turns out not to
need is dropped if it has not started.

The decoding itself is vendored in ``kaldi/`` rather than depended on. What
this module adds is the app's shape around it: the graphs and the resident
decoders brought up once at startup, the retry, the second opinion and the
boundary.

A detector that fires before the speaker has finished leaves the last
phoneme outside the window, and the thresholds are then applied to a truncated phrase. When
the alignment puts the end of the phrase hard against the end of the window,
that is what happened, and the fix is to slide the window forward over audio
from after the detection. The experimental app measured this both ways
across four speakers: sliding always cost two of them (-1.4 and -2.8 points)
what it gained the one being truncated, while sliding only on a pinned split
gained +3.8 and +0.7 and took nothing from anyone. So the window grows only
when the alignment asks for it, and the app waits for that much more of the
run to arrive rather than asking Home Assistant for it.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import tempfile
import wave
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from .kaldi import (
    ResidentDecoder,
    ServiceConfig,
    SharedDecoder,
    SpeechTools,
    Verifier as KaldiDecode,
    VerifyResult,
    load_config,
    maybe_start_decoder,
    maybe_start_shared_decoder,
    prepare_model,
    train_wake_word,
)
from .protocol import (
    SAMPLE_CHANNELS,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    WakeWordInfo,
    bytes_to_ms,
    ms_to_bytes,
)
from .verify import (
    SPLIT_KALDI,
    SPLIT_NONE,
    SPLIT_PLACED,
    MoreAudio,
    Verdict,
    Verifier,
    VerifyRequest,
)

from .ctc_wake import KALDI_LEAD, PLACE_BEFORE_SECONDS
from .wake_ratio import OVERRIDABLE

if TYPE_CHECKING:
    from .ctc_wake import CtcWake, Encoded

_LOGGER = logging.getLogger(__name__)

TAIL_MS = 300
"""How far the window slides when the wake phrase ran off its end, and how
far past the detection the end of the phrase is looked for."""

EDGE_SECONDS = 0.03
"""The alignment is "at the end" of the window within this much of it."""

RATIO_WINDOW_MS = 1500
"""The second opinion's window, ending where Kaldi's did: the pre-roll it
was calibrated on."""

DECODES_KEPT = 16
"""Windows whose decodes are remembered, for a verifier asked again once more
audio has arrived."""

ENCODINGS_KEPT = 8
"""Slices whose Parakeet encodings are remembered, for the same reason."""

OPINION = "Parakeet second opinion"
PLACEMENT = "Parakeet boundary placement"

BYTE_RATE = SAMPLE_RATE * SAMPLE_WIDTH

class KaldiVerifier(Verifier):
    """The vendored decoder, with one decode per configured wake word.

    Everything is brought up at startup -- the tools checked, the acoustic
    model prepared, a graph built or found in the cache for each wake word,
    and a resident decoder started for it -- so the first wake word of the
    day costs what the rest do, and ``/info`` is true as soon as it answers.
    """

    def __init__(
        self,
        config_path: Path,
        train_dir: Path | None = None,
        split: str = SPLIT_PLACED,
    ) -> None:
        self.config_path = Path(config_path)
        self.split = split
        self.config: ServiceConfig = load_config(self.config_path)
        if train_dir is not None:
            # Graphs are cached build output, not configuration: in the app
            # they belong in /data, which survives an update, and not in the
            # image beside the config that named them.
            self.config.train_dir = Path(train_dir)
        self._decodes: dict[str, KaldiDecode] = {}
        self._pools: list[ResidentDecoder] = []
        self._shared: list[SharedDecoder] = []
        self._decoding: set[asyncio.Task[VerifyResult]] = set()
        self._decoded: dict[tuple[str, bytes], VerifyResult] = {}
        self._in_flight: dict[tuple[str, bytes], asyncio.Task[VerifyResult]] = {}
        self._encodings: dict[tuple[str, bytes], asyncio.Task[Encoded]] = {}
        self.ctc: CtcWake | None = None
        """Parakeet's CTC head, once it is downloaded and loaded."""

    @property
    def wake_words(self) -> list[WakeWordInfo]:
        return [
            WakeWordInfo(id=wake_id, phrase=wake.phrase_text)
            for wake_id, wake in self.config.wake_words.items()
        ]

    async def start(self) -> None:
        tools = SpeechTools.from_dir(self.config.tools_dir)
        models = {
            model_id: prepare_model(
                model_id, model_config.directory, self.config.train_dir
            )
            for model_id, model_config in self.config.models.items()
        }

        graph_dirs: dict[str, Path] = {}
        for wake_id, wake_word in self.config.wake_words.items():
            graph_dirs[wake_id] = await train_wake_word(
                wake_word, models[wake_word.model], self.config.train_dir, tools
            )

        # One set of decoders for every wake word, where the models allow it:
        # the acoustic model is nearly all of what a decoder costs resident,
        # and it is the same one for all of them. The set is one process per
        # decoder group (pool.SharedDecoder). Wake words from different
        # models keep their own, since the model is what is being shared.
        shared: dict[str, SharedDecoder] = {}
        if self.config.resident_decoders:
            by_model: dict[str, dict[str, Path]] = {}
            for wake_id, wake_word in self.config.wake_words.items():
                by_model.setdefault(wake_word.model, {})[wake_id] = graph_dirs[
                    wake_id
                ]
            for model_id, dirs in by_model.items():
                pool = await maybe_start_shared_decoder(
                    None, models[model_id], dirs, tools, self.config.decoder
                )
                if pool is not None:
                    self._shared.append(pool)
                    shared.update(dict.fromkeys(dirs, pool))

        for wake_id, wake_word in self.config.wake_words.items():
            model = models[wake_word.model]
            graph_dir = graph_dirs[wake_id]
            pool: object | None = None
            if wake_id in shared:
                pool = shared[wake_id].view(wake_id)
            elif self.config.resident_decoders:
                # Without the daemon every decode spawns a Kaldi process
                # instead, which works and is slower: on one window of
                # "okay nabu", 42 ms against roughly 200 ms.
                pool = await maybe_start_decoder(
                    None, model, graph_dir, tools, self.config.decoder
                )
                if pool is not None:
                    self._pools.append(pool)
            self._decodes[wake_id] = KaldiDecode(
                wake_word, model, graph_dir, tools, pool, self.config.decoder
            )
            _LOGGER.debug("Ready to verify %s", wake_id)

    async def stop(self) -> None:
        pools, self._pools = self._pools, []
        shared, self._shared = self._shared, []
        self._decodes = {}
        await asyncio.gather(
            *(pool.stop() for pool in (*pools, *shared)), return_exceptions=True
        )

    async def verify(
        self, request: VerifyRequest, pcm: bytes, final: bool
    ) -> Verdict | MoreAudio:
        assert self._decodes, "start() first"
        wake = self.config.resolve(request.wake_word_phrase)
        if wake is None:
            # Home Assistant asked about a wake word /info never offered.
            return Verdict(accepted=True, reason="unknown_wake_word")

        start, end = self._window(request, len(pcm))
        tail = ms_to_bytes(TAIL_MS)
        ctc = self.ctc if (self.ctc is not None and self.ctc.knows(wake.id)) else None
        may_place = ctc is not None and self.split == SPLIT_PLACED
        has_tail = len(pcm) >= end + tail or final

        # Parakeet's encoder, beside the decode rather than after it: the
        # second opinion's window now, placement's once the audio past the
        # detection is in. Whether either is needed is Kaldi's to say.
        speculative: list[asyncio.Task[Encoded]] = []
        if ctc is not None:
            if opinion_pcm := self._opinion_pcm(pcm, end):
                speculative.append(self._encode(ctc, OPINION, opinion_pcm))
            if may_place and has_tail:
                speculative.append(self._encode(ctc, PLACEMENT, self._placement_pcm(pcm, end)))

        decoding = self._background(self._decode(wake.id, pcm[start:end]))
        if may_place and not has_tail:
            # Placement will need the audio past the detection. If Kaldi has
            # not answered by the time it should be here, fetch it now, so
            # that placement's encoder starts while the decode is running.
            missing_ms = TAIL_MS - bytes_to_ms(len(pcm) - end)
            done, _ = await asyncio.wait({decoding}, timeout=max(0, missing_ms) / 1000)
            if not done:
                return MoreAudio(ms=missing_ms)

        try:
            verdict = await self._judged(
                wake.id, pcm, final, start, end, await asyncio.shield(decoding), ctc
            )
        except BaseException:
            self._drop(speculative)
            raise
        if isinstance(verdict, Verdict):
            self._drop(speculative)
        return verdict

    async def _judged(
        self,
        wake_id: str,
        pcm: bytes,
        final: bool,
        start: int,
        end: int,
        result: VerifyResult,
        ctc: CtcWake | None,
    ) -> Verdict | MoreAudio:
        """The verdict, once Kaldi has decoded the window."""
        tail = ms_to_bytes(TAIL_MS)
        if result.error is not None:
            return self._unverified(result)
        offset = start
        if (not result.accepted) and self._ran_into_edge(result, end - start):
            # The phrase ended at the edge of the window, which means the
            # detector fired before the speaker had finished and the
            # thresholds were applied to a phrase that had not finished
            # inside it. Slide the window forward over audio from after the
            # detection.
            if len(pcm) < end + tail and not final:
                return MoreAudio(ms=TAIL_MS - bytes_to_ms(len(pcm) - end))
            # A satellite that stopped streaming is judged on what there is.
            if len(pcm) >= end + tail:
                retry = await self._decode(wake_id, pcm[start + tail : end + tail])
                if (retry.error is None) and (retry.accepted or (retry.split is not None)):
                    result, offset = retry, start + tail

        second_opinion = (
            ctc is not None and (not result.accepted) and result.rejected_by in OVERRIDABLE
        )
        placing = (
            ctc is not None
            and self.split == SPLIT_PLACED
            and result.split is not None
            and (result.accepted or second_opinion)
        )
        if placing and len(pcm) < end + tail and not final:
            # Placement hears past the detection, as far as the retry does.
            return MoreAudio(ms=TAIL_MS - bytes_to_ms(len(pcm) - end))

        verdict = self._verdict(result, offset)
        if second_opinion:
            assert ctc is not None
            # The window the encoder started on, unless the retry moved it.
            window_end = offset + (end - start)
            opinion_pcm = self._opinion_pcm(pcm, window_end)
            opinion = (
                await ctc.second_opinion(
                    wake_id,
                    result.rejected_by,
                    await asyncio.shield(self._encode(ctc, OPINION, opinion_pcm)),
                )
                if opinion_pcm
                else None
            )
            if opinion is not None:
                verdict.detail["second_opinion"] = {
                    "overturned": opinion.overturned,
                    "score": opinion.score,
                    "rival": opinion.rival,
                    "rival_margin": opinion.rival_margin,
                }
                if opinion.overturned:
                    verdict = replace(
                        verdict, accepted=True, reason=f"overturned_{result.rejected_by}"
                    )
        if verdict.accepted and result.split is not None:
            verdict = await self._boundary(verdict, wake_id, result, offset, pcm, end, ctc)
        return verdict

    # ------------------------------------------------------------------

    def _window(self, request: VerifyRequest, available: int) -> tuple[int, int]:
        """Which bytes of the window to decode.

        It ends at the detection, because that is where the wake word ends.
        It starts at most ``max_window_seconds`` earlier: decode time is
        roughly linear in window length, and the cap is also what the
        configured confusables were measured against. So what is dropped
        from a long pre-roll is its oldest audio, not the wake word.
        """
        end = min(
            ms_to_bytes(request.wake_word_audio_ms)
            if request.wake_word_audio_ms > 0
            else available,
            available,
        )
        return max(0, end - ms_to_bytes(self.config.max_window_seconds * 1000)), end

    async def _boundary(
        self,
        verdict: Verdict,
        wake_id: str,
        result: VerifyResult,
        offset: int,
        pcm: bytes,
        end: int,
        ctc: CtcWake | None,
    ) -> Verdict:
        """Where speech-to-text should start, for an accepted wake word.
        ``end`` is the detection, in bytes into ``pcm``."""
        if self.split == SPLIT_NONE:
            return verdict
        assert result.split is not None
        offset_s = bytes_to_ms(offset) / 1000
        kaldi_end = offset_s + result.split
        if self.split == SPLIT_KALDI:
            return replace(verdict, wake_word_audio_ms=round(kaldi_end * 1000))
        if ctc is None:
            # The CTC head is not there yet (or knows no such wake word).
            return replace(verdict, wake_word_audio_ms=round((kaldi_end + KALDI_LEAD) * 1000))

        placement_pcm = self._placement_pcm(pcm, end)
        encoded = await asyncio.shield(self._encode(ctc, PLACEMENT, placement_pcm))
        placed, spelled = await ctc.place(
            wake_id, encoded, self._placement_start(end) / BYTE_RATE, kaldi_end
        )
        verdict.detail["placed_ms"] = round(placed * 1000)
        verdict.detail["placed_as"] = spelled
        return replace(verdict, wake_word_audio_ms=round(placed * 1000))

    def attach_ctc(self, ctc: CtcWake) -> None:
        self.ctc = ctc

    async def _decode(self, wake_id: str, window: bytes) -> VerifyResult:
        # A verifier asked to wait for more audio is asked again with all of
        # it, and decodes the same windows: those are remembered, and one
        # still being decoded is waited for rather than started again.
        key = (wake_id, hashlib.blake2b(window, digest_size=16).digest())
        if (known := self._decoded.get(key)) is not None:
            return known
        # A resident decoder answers requests in the order they came, so one
        # given up halfway leaves its answer to be read by the next request as
        # its own, and deletes the file it was still to read. The run that
        # wanted it may be cancelled; the decode runs to its end regardless.
        task = self._in_flight.get(key)
        if task is None:
            task = asyncio.ensure_future(self._decode_window(wake_id, window))
            self._in_flight[key] = task
            self._decoding.add(task)
            task.add_done_callback(self._decoding.discard)
            task.add_done_callback(lambda _task: self._in_flight.pop(key, None))
        result = await asyncio.shield(task)
        if result.error is None:
            self._decoded[key] = result
            while len(self._decoded) > DECODES_KEPT:
                self._decoded.pop(next(iter(self._decoded)))
        return result

    async def _decode_window(self, wake_id: str, window: bytes) -> VerifyResult:
        # The decoder reads a WAV file, not a buffer.
        with tempfile.NamedTemporaryFile(suffix=".wav") as temp:
            with wave.open(temp.name, "wb") as wav_file:
                wav_file.setnchannels(SAMPLE_CHANNELS)
                wav_file.setsampwidth(SAMPLE_WIDTH)
                wav_file.setframerate(SAMPLE_RATE)
                wav_file.writeframes(window)
            return await self._decodes[wake_id].verify(Path(temp.name))

    def _background(self, coro) -> asyncio.Task:
        """``coro`` as a task the verifier keeps hold of, so that one it
        returns without waiting for runs on and is found again."""
        task = asyncio.ensure_future(coro)
        self._decoding.add(task)
        task.add_done_callback(self._decoding.discard)
        task.add_done_callback(_retrieve)
        return task

    def _encode(self, ctc: CtcWake, stage: str, pcm: bytes) -> asyncio.Task[Encoded]:
        """Parakeet's encoder over ``pcm``: started now, or already under way
        or done for the same audio."""
        key = (stage, hashlib.blake2b(pcm, digest_size=16).digest())
        task = self._encodings.get(key)
        if task is None or task.cancelled():
            task = asyncio.ensure_future(ctc.encode(stage, pcm))
            task.add_done_callback(_retrieve)
            self._encodings[key] = task
            while len(self._encodings) > ENCODINGS_KEPT:
                old = self._encodings.pop(next(iter(self._encodings)))
                if not old.done():
                    old.cancel()
        return task

    @staticmethod
    def _drop(tasks: list[asyncio.Task[Encoded]]) -> None:
        """Encodings the verdict did not need: one that has not reached the
        model never will, and one that has finishes holding it (ctc_wake)."""
        for task in tasks:
            if not task.done():
                task.cancel()

    @staticmethod
    def _opinion_pcm(pcm: bytes, window_end: int) -> bytes:
        """The second opinion's window: the pre-roll it was calibrated on,
        ending where Kaldi's did."""
        return pcm[max(0, window_end - ms_to_bytes(RATIO_WINDOW_MS)) : window_end]

    @staticmethod
    def _placement_start(end: int) -> int:
        return max(0, end - ms_to_bytes(PLACE_BEFORE_SECONDS * 1000))

    def _placement_pcm(self, pcm: bytes, end: int) -> bytes:
        """Placement's audio: from ``PLACE_BEFORE_SECONDS`` before the
        detection to ``TAIL_MS`` past it, or as far as there is."""
        return pcm[self._placement_start(end) : end + ms_to_bytes(TAIL_MS)]

    @staticmethod
    def _ran_into_edge(result: VerifyResult, window_bytes: int) -> bool:
        """Did the wake phrase end at the very end of the window?

        Then the aligner had nowhere else to put it, and the thresholds were
        applied to a phrase that had not finished inside the window.
        """
        if result.split is None:
            return False
        return result.split >= (window_bytes / (SAMPLE_RATE * SAMPLE_WIDTH)) - EDGE_SECONDS

    @staticmethod
    def _unverified(result: VerifyResult) -> Verdict:
        """A decode that failed says nothing about the audio, and refusing on
        its behalf would silence the satellite."""
        return Verdict(accepted=True, reason="error", detail=result.to_dict())

    def _verdict(self, result: VerifyResult, offset: int) -> Verdict:
        """The library's result, with its times moved back to the window's start."""
        split_ms = result.split_ms
        if split_ms is not None:
            split_ms += bytes_to_ms(offset)
        detail = result.to_dict()
        if offset:
            detail["offset_ms"] = bytes_to_ms(offset)
        if split_ms is not None:
            # Always reported, so the alignment can be compared against
            # whatever boundary is sent.
            detail["split_ms"] = split_ms
        return Verdict(
            accepted=result.accepted,
            reason=result.rejected_by,
            confusable=(result.confusable_words or None)
            if result.rejected_by == "confusable"
            else None,
            detail=detail,
        )


def _retrieve(task: asyncio.Task) -> None:
    """Read a finished task's error, so that one nobody waited for is not
    reported as never retrieved."""
    if not task.cancelled() and (error := task.exception()) is not None:
        _LOGGER.debug("Background verification work failed: %r", error)
