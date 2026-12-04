"""Judge custom wake words with a microWakeWord model.

The satellite detects with a microWakeWord model on the device. When Home
Assistant asks it for wake word audio it may detect at a lower cutoff,
trusting the app to catch what that lets through. This is the catch: the
same kind of model, run here on the window the satellite sent, with the
decision rule of the device -- the running mean of the last
``sliding_window_size`` scores reaching ``probability_cutoff``.

A model is described by the manifest ESPHome itself reads (``type: micro``):
its ``wake_word`` is the phrase the satellite reports, ``model`` the TFLite
file beside it, and ``micro.probability_cutoff`` and
``micro.sliding_window_size`` the rule. Giving the judge the very manifest
the satellites are built with keeps the phrase and the rule in step.

Every window is scored by a fresh interpreter: a streaming model carries
state from one invoke to the next, and a window must not inherit another
satellite's. The model file is re-read when it changes on disk, so a new
model takes effect at the next detection, without a restart.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import WakeWordInfo, bytes_to_ms, ms_to_bytes, normalize_wake_word
from .verify import MoreAudio, Verdict, Verifier, VerifyRequest

_LOGGER = logging.getLogger(__name__)

FEATURE_STEP_MS = 10
FRAME_BYTES = 160 * 2
"""One feature frame: 10 ms of 16 kHz 16-bit audio."""

N_MELS = 40

DEFAULT_EXTRA_MS = 300
"""How far past the detection to look before refusing. A satellite that
detects at a lower cutoff fires before the running mean reaches the
judge's, which may come a few invokes later."""

REASON = "below_cutoff"


class ModelError(Exception):
    """A manifest or model that cannot be used."""


@dataclass(frozen=True)
class Manifest:
    """What a microWakeWord manifest says, with any overrides applied."""

    wake_word: str
    model_path: Path
    probability_cutoff: float
    sliding_window_size: int

    @staticmethod
    def load(
        path: Path, cutoff: float | None = None, window: int | None = None
    ) -> Manifest:
        try:
            data = json.loads(Path(path).read_text())
            micro = data["micro"]
            manifest = Manifest(
                wake_word=str(data["wake_word"]),
                model_path=Path(path).parent / str(data["model"]),
                probability_cutoff=float(
                    micro["probability_cutoff"] if cutoff is None else cutoff
                ),
                sliding_window_size=int(
                    micro["sliding_window_size"] if window is None else window
                ),
            )
        except (OSError, ValueError, KeyError, TypeError) as err:
            raise ModelError(f"{path}: not a microWakeWord manifest ({err})") from err
        if data.get("type", "micro") != "micro":
            raise ModelError(f"{path}: a {data.get('type')!r} model, not a micro one")
        if not 0.0 < manifest.probability_cutoff <= 1.0:
            raise ModelError(f"{path}: cutoff {manifest.probability_cutoff} out of (0, 1]")
        if manifest.sliding_window_size < 1:
            raise ModelError(f"{path}: window {manifest.sliding_window_size} below 1")
        return manifest


@dataclass(frozen=True)
class Judgement:
    accepted: bool
    peak: float
    """The highest running mean seen."""
    at_ms: int
    """Where the running mean first reached the cutoff, or peaked when it
    never did, from the start of the window."""


def judge_scores(
    scores: list[float], cutoff: float, window: int, step_ms: float
) -> Judgement:
    """The device's rule over a sequence of scores: the running mean of the
    last ``window`` scores -- fewer at the very start, as on the device --
    reaching ``cutoff`` anywhere is a detection."""
    recent: list[float] = []
    peak, peak_index = 0.0, 0
    for index, score in enumerate(scores):
        recent.append(score)
        if len(recent) > window:
            recent.pop(0)
        mean = sum(recent) / len(recent)
        if mean >= cutoff:
            return Judgement(True, mean, round((index + 1) * step_ms))
        if mean > peak:
            peak, peak_index = mean, index
    return Judgement(False, peak, round((peak_index + 1) * step_ms))


def _interpreter(content: bytes) -> Any:
    from ai_edge_litert.interpreter import Interpreter  # pylint: disable=import-outside-toplevel

    interpreter = Interpreter(model_content=content)
    interpreter.allocate_tensors()
    return interpreter


def _features(pcm: bytes) -> list[np.ndarray]:
    """Every complete 10 ms frame's 40 features, warm-up excluded."""
    from pymicro_features import MicroFrontend  # pylint: disable=import-outside-toplevel

    frontend = MicroFrontend()
    frames: list[np.ndarray] = []
    for start in range(0, len(pcm) - FRAME_BYTES + 1, FRAME_BYTES):
        output = frontend.process_samples(pcm[start : start + FRAME_BYTES])
        if output.features:
            frames.append(np.array(output.features, dtype=np.float32))
    return frames


def score(content: bytes, pcm: bytes) -> tuple[list[float], int]:
    """One score per invoke over ``pcm``, from a fresh interpreter, and how
    many feature frames an invoke takes (its stride)."""
    interpreter = _interpreter(content)
    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    tensor = inputs[0]
    shape = tensor["shape"]
    stride = int(shape[1]) if len(shape) == 3 else 1

    quant = tensor.get("quantization_parameters") or {}
    in_scale = (quant.get("scales") or [0.0])[0]
    in_zero = (quant.get("zero_points") or [0])[0]
    out_zero = outputs[0]["quantization_parameters"]["zero_points"][0]

    # Models that keep their state outside: carried from invoke to invoke.
    states = [
        [detail["index"], outputs[i + 1]["index"], np.zeros(detail["shape"], detail["dtype"])]
        for i, detail in enumerate(inputs[1:])
    ]

    scores: list[float] = []
    window = np.zeros((stride, N_MELS), dtype=np.float32)
    filled = 0
    for frame in _features(pcm):
        window = np.roll(window, -1, axis=0)
        window[-1] = frame
        filled += 1
        if filled < stride:
            continue
        filled = 0
        features = window.reshape(shape)
        if in_scale:
            features = features / in_scale + in_zero
        interpreter.set_tensor(tensor["index"], features.astype(tensor["dtype"]))
        for state in states:
            interpreter.set_tensor(state[0], state[2])
        interpreter.invoke()
        raw = float(interpreter.get_tensor(outputs[0]["index"]).flat[0])
        for state in states:
            state[2] = interpreter.get_tensor(state[1]).copy()
        scores.append(min(1.0, max(0.0, (raw - float(out_zero)) / 255.0)))
    return scores, stride


def validate(content: bytes) -> None:
    """Raise unless ``content`` is a model that loads and scores audio."""
    scores, _ = score(content, b"\x00\x00" * 16000)
    if not scores:
        raise ModelError("the model gave no score on a second of silence")


class MicroModel:
    """One manifest's model, re-read whenever its file changes."""

    def __init__(self, manifest: Manifest) -> None:
        self.manifest = manifest
        self._lock = threading.Lock()
        self._stamp: tuple[int, int] | None = None
        self._content = b""
        self.sha256 = ""

    @property
    def wake_word(self) -> WakeWordInfo:
        return WakeWordInfo(
            id=normalize_wake_word(self.manifest.wake_word), phrase=self.manifest.wake_word
        )

    def load(self) -> None:
        """Read the model if it changed, checking that it scores. Blocking."""
        path = self.manifest.model_path
        try:
            stat = path.stat()
        except OSError as err:
            raise ModelError(f"{path}: {err}") from err
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if stamp == self._stamp:
                return
            content = path.read_bytes()
            validate(content)
            self._content, self._stamp = content, stamp
            self.sha256 = hashlib.sha256(content).hexdigest()
        _LOGGER.info(
            "%s: model %s (%s, cutoff %.2f, window %d)",
            self.manifest.wake_word,
            path.name,
            self.sha256[:12],
            self.manifest.probability_cutoff,
            self.manifest.sliding_window_size,
        )

    def judge(self, pcm: bytes) -> Judgement:
        """The device's rule over ``pcm``. Blocking."""
        try:
            self.load()
        except Exception:  # pylint: disable=broad-except
            # A replacement that does not load leaves the last good model.
            if not self._content:
                raise
            _LOGGER.exception("%s: keeping the previous model", self.manifest.wake_word)
        scores, stride = score(self._content, pcm)
        return judge_scores(
            scores,
            self.manifest.probability_cutoff,
            self.manifest.sliding_window_size,
            stride * FEATURE_STEP_MS,
        )


class MicroVerifier(Verifier):
    """Verifies the wake words of the microWakeWord models it was given.

    A model that cannot be loaded at start is left out, and its wake word is
    not announced: a satellite that detects at a lower cutoff because a
    judge was announced must never be left without one.
    """

    def __init__(self, models: list[MicroModel], extra_ms: int = DEFAULT_EXTRA_MS) -> None:
        self._models = list(models)
        self.extra_ms = max(0, int(extra_ms))

    @property
    def models(self) -> list[MicroModel]:
        return list(self._models)

    @property
    def wake_words(self) -> list[WakeWordInfo]:
        return [model.wake_word for model in self._models]

    def model_for(self, wake_word: str) -> MicroModel | None:
        wanted = normalize_wake_word(wake_word)
        for model in self._models:
            if model.wake_word.id == wanted:
                return model
        return None

    async def start(self) -> None:
        loaded: list[MicroModel] = []
        for model in self._models:
            try:
                await asyncio.to_thread(model.load)
            except Exception:  # pylint: disable=broad-except
                _LOGGER.exception(
                    "%s: cannot load its model; it will not be announced",
                    model.manifest.wake_word,
                )
                continue
            loaded.append(model)
        self._models = loaded

    async def verify(
        self, request: VerifyRequest, pcm: bytes, final: bool
    ) -> Verdict | MoreAudio:
        model = self.model_for(request.wake_word_phrase)
        if model is None:
            return Verdict(accepted=True, reason="unknown_wake_word")

        judgement = await asyncio.to_thread(model.judge, pcm)
        detail = {
            "peak": round(judgement.peak, 4),
            "at_ms": judgement.at_ms,
            "window_ms": bytes_to_ms(len(pcm)),
            "cutoff": model.manifest.probability_cutoff,
            "sliding_window": model.manifest.sliding_window_size,
            "model": model.sha256[:12],
        }
        if judgement.accepted:
            return Verdict(accepted=True, detail=detail)

        enough = ms_to_bytes(request.wake_word_audio_ms + self.extra_ms)
        if (not final) and len(pcm) < enough:
            return MoreAudio(ms=bytes_to_ms(enough - len(pcm)))
        return Verdict(accepted=False, reason=REASON, detail=detail)
