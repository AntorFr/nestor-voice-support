"""Keep the wake word audio of custom wake words, to train their models on.

A satellite that sends wake word audio sends the window it fired on: the
best material there is for the next model, positives and false wakes alike,
recorded by the device's own microphone in the room it lives in. This keeps
that window -- and nothing past it unless asked -- for the wake words it is
told to, with what became of the detection beside it.

Layout, shared with the tools that pull and triage it::

    {root}/
        triggered/
            {satellite}/
                20261204_195000_a1b2c3d4.wav    16 kHz 16-bit mono
                20261204_195000_a1b2c3d4.json   what happened to it
        index.jsonl                             one line per kept clip

The file system is the truth (``drain.py`` reads it); ``index.jsonl`` is an
append-only convenience.

Recordings stay where they are written: nothing here sends them anywhere.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
import wave
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .protocol import (
    SAMPLE_CHANNELS,
    SAMPLE_RATE,
    SAMPLE_WIDTH,
    bytes_to_ms,
    ms_to_bytes,
    normalize_wake_word,
)

_LOGGER = logging.getLogger(__name__)

KIND = "triggered"
SOURCE = "wake_word_audio"
"""Where a clip came from, for the triage tools: the window a satellite sent
with its detection (as opposed to one cut from a continuous stream)."""

SATELLITE_DOMAIN = "assist_satellite."
MIN_MS = 400
"""Shorter windows are not worth keeping: nothing to learn from."""


@dataclass(frozen=True)
class Capture:
    """One detection, as the run saw it."""

    wake_word_phrase: str
    satellite_id: str | None
    wake_word_audio_ms: int
    """Where the satellite put the detection, from the start of ``pcm``."""

    outcome: str
    """``accepted``, ``rejected``, or ``undecided`` when the run ended first."""

    reason: str | None
    pcm: bytes
    judge: dict[str, Any] | None = None
    """What the verifier measured, when one judged it (scores, cutoff,
    model): what a triage needs to see where the rule fell."""


def device_name(satellite_id: str | None) -> str:
    """A directory name for the satellite: its entity id without the domain,
    reduced to safe characters."""
    name = satellite_id or "unknown"
    if name.startswith(SATELLITE_DOMAIN):
        name = name[len(SATELLITE_DOMAIN) :]
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name)
    return safe[:48].strip("_.") or "unknown"


class CaptureStore:
    """Writes the clips of the wake words it was given, under ``root``."""

    def __init__(
        self, root: Path, wake_words: Iterable[str], tail_ms: int = 0
    ) -> None:
        self.root = Path(root)
        self.index = self.root / "index.jsonl"
        self.tail_ms = max(0, int(tail_ms))
        self._wake_ids = {normalize_wake_word(w) for w in wake_words}
        self._index_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self._wake_ids)

    def wants(self, wake_word_phrase: str | None) -> bool:
        return (wake_word_phrase is not None) and (
            normalize_wake_word(wake_word_phrase) in self._wake_ids
        )

    def window(self, pcm: bytes, wake_word_audio_ms: int) -> bytes:
        """The part of the run to keep: up to the detection, plus the tail.
        A run that did not say where the detection is keeps nothing."""
        if wake_word_audio_ms <= 0:
            return b""
        return pcm[: ms_to_bytes(wake_word_audio_ms + self.tail_ms)]

    def save(self, capture: Capture) -> Path | None:
        """Write one clip and its sidecar; None when it was not kept.

        Blocking: call it off the event loop.
        """
        if not self.wants(capture.wake_word_phrase):
            return None
        pcm = self.window(capture.pcm, capture.wake_word_audio_ms)
        duration_ms = bytes_to_ms(len(pcm))
        if duration_ms < MIN_MS:
            _LOGGER.debug("Not keeping a %d ms window", duration_ms)
            return None

        now = datetime.now().astimezone()
        device = device_name(capture.satellite_id)
        stem = f"{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        wav_path = self.root / KIND / device / f"{stem}.wav"
        wav_path.parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(SAMPLE_CHANNELS)
            wav.setsampwidth(SAMPLE_WIDTH)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm)

        meta = {
            "ts": now.isoformat(),
            "device": device,
            "kind": KIND,
            "path": str(wav_path),
            "duration_s": round(duration_ms / 1000, 3),
            "rate": SAMPLE_RATE,
            "width": SAMPLE_WIDTH,
            "channels": SAMPLE_CHANNELS,
            "source": SOURCE,
            "satellite_id": capture.satellite_id,
            "wake_word_phrase": capture.wake_word_phrase,
            "wake_word_audio_ms": capture.wake_word_audio_ms,
            "tail_ms": self.tail_ms,
            "outcome": capture.outcome,
            "reason": capture.reason,
            "judge": capture.judge,
        }
        wav_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        with self._index_lock, open(self.index, "a", encoding="utf-8") as index:
            index.write(json.dumps(meta) + "\n")

        _LOGGER.info(
            "%s: %s: kept %.1f s (%s)",
            device,
            capture.wake_word_phrase,
            duration_ms / 1000,
            capture.outcome,
        )
        return wav_path
