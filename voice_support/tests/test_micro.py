"""The microWakeWord judge: its rule, its manifests, and replacing its model.

No model ships with this repository, so the TFLite path is exercised only
when ``MICRO_TEST_MANIFEST`` names a manifest (its model beside it); the
rest stands the scores in.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice import drain, micro  # noqa: E402
from voice.capture import CaptureStore  # noqa: E402
from voice.custom import CompositeVerifier, CustomVerifier, parse_wake_words  # noqa: E402
from voice.micro import (  # noqa: E402
    Judgement,
    Manifest,
    MicroModel,
    MicroVerifier,
    ModelError,
    judge_scores,
)
from voice.protocol import RunStart, ms_to_bytes  # noqa: E402
from voice.server import build_app  # noqa: E402
from voice.verify import MoreAudio, Verdict, VerifyRequest  # noqa: E402

NESTOR = "Ok Nestor / Dis Nestor"
SATELLITE = "assist_satellite.voice_office_satellite_assist"


def pcm(ms: int) -> bytes:
    return b"\x00\x00" * (ms_to_bytes(ms) // 2)


def write_manifest(folder: Path, cutoff=0.97, window=5, model=b"model", **extra) -> Path:
    (folder / "nestor.tflite").write_bytes(model)
    data = {
        "type": "micro",
        "wake_word": NESTOR,
        "model": "nestor.tflite",
        "micro": {"probability_cutoff": cutoff, "sliding_window_size": window},
        **extra,
    }
    path = folder / "nestor.json"
    path.write_text(json.dumps(data))
    return path


class ScriptedModel(MicroModel):
    """A model whose judgement the test decides, per call."""

    def __init__(self, manifest, judgements):
        super().__init__(manifest)
        self.judgements = list(judgements)
        self.windows = []
        self.sha256 = "0123456789abcdef"

    def load(self):
        pass

    def judge(self, pcm_data):
        self.windows.append(len(pcm_data))
        return self.judgements.pop(0)


# ----------------------------------------------------------------------
# The rule: the device's running mean


def test_the_running_mean_must_reach_the_cutoff():
    # A single high score is not enough over a window of 5 ...
    assert not judge_scores([0.0, 0.0, 0.0, 0.0, 0.99, 0.0], 0.97, 5, 30).accepted
    # ... five in a row are
    judgement = judge_scores([0.1, 0.99, 0.99, 0.99, 0.99, 0.99], 0.97, 5, 30)
    assert judgement.accepted
    assert judgement.at_ms == 6 * 30


def test_the_window_is_shorter_at_the_start_as_on_the_device():
    assert judge_scores([0.98], 0.97, 5, 30).accepted


def test_a_refusal_says_how_close_it_came():
    judgement = judge_scores([0.2, 0.6, 0.4], 0.97, 2, 30)
    assert not judgement.accepted
    assert judgement.peak == pytest.approx(0.5)
    assert judgement.at_ms == 3 * 30


def test_no_scores_is_no_detection():
    assert judge_scores([], 0.5, 5, 30) == Judgement(False, 0.0, 30)


# ----------------------------------------------------------------------
# Manifests


def test_a_manifest_names_the_wake_word_the_model_and_the_rule(tmp_path):
    manifest = Manifest.load(write_manifest(tmp_path))
    assert manifest.wake_word == NESTOR
    assert manifest.model_path == tmp_path / "nestor.tflite"
    assert (manifest.probability_cutoff, manifest.sliding_window_size) == (0.97, 5)


def test_overrides_replace_the_manifest_s_rule(tmp_path):
    manifest = Manifest.load(write_manifest(tmp_path), cutoff=0.6, window=10)
    assert (manifest.probability_cutoff, manifest.sliding_window_size) == (0.6, 10)


@pytest.mark.parametrize(
    "broken",
    [
        {"type": "openwakeword"},
        {"micro": {"probability_cutoff": 1.5, "sliding_window_size": 5}},
        {"micro": {"probability_cutoff": 0.9, "sliding_window_size": 0}},
        {"micro": {}},
    ],
)
def test_a_manifest_that_cannot_be_used_is_refused(tmp_path, broken):
    with pytest.raises(ModelError):
        Manifest.load(write_manifest(tmp_path, **broken))


def test_a_judged_wake_word_is_announced_by_its_phrase(tmp_path):
    model = MicroModel(Manifest.load(write_manifest(tmp_path)))
    assert model.wake_word.id == "ok_nestor__dis_nestor"


# ----------------------------------------------------------------------
# Verifying


def _verifier(tmp_path, *judgements, extra_ms=300):
    model = ScriptedModel(Manifest.load(write_manifest(tmp_path)), judgements)
    return MicroVerifier([model], extra_ms=extra_ms), model


def test_accepted_at_once_with_what_it_measured(tmp_path):
    verifier, _ = _verifier(tmp_path, Judgement(True, 0.98, 1200))
    verdict = asyncio.run(verifier.verify(VerifyRequest(NESTOR, wake_word_audio_ms=1500), pcm(1500), False))
    assert verdict.accepted
    assert verdict.detail["peak"] == 0.98
    assert verdict.detail["cutoff"] == 0.97
    assert verdict.detail["model"] == "0123456789ab"
    # The satellite's boundary stands
    assert verdict.wake_word_audio_ms is None


def test_it_looks_past_the_detection_before_refusing(tmp_path):
    verifier, model = _verifier(tmp_path, Judgement(False, 0.6, 1400), Judgement(False, 0.7, 1500))
    request = VerifyRequest(NESTOR, wake_word_audio_ms=1500)

    first = asyncio.run(verifier.verify(request, pcm(1500), False))
    assert first == MoreAudio(ms=300)

    verdict = asyncio.run(verifier.verify(request, pcm(1800), False))
    assert (verdict.accepted, verdict.reason) == (False, micro.REASON)
    assert model.windows == [ms_to_bytes(1500), ms_to_bytes(1800)]


def test_with_no_more_audio_coming_it_decides_on_what_there_is(tmp_path):
    verifier, _ = _verifier(tmp_path, Judgement(False, 0.6, 1400))
    verdict = asyncio.run(verifier.verify(VerifyRequest(NESTOR, wake_word_audio_ms=1500), pcm(1500), True))
    assert not verdict.accepted


def test_a_model_that_does_not_load_is_not_announced(tmp_path, monkeypatch):
    monkeypatch.setattr(micro, "validate", lambda content: (_ for _ in ()).throw(ModelError("bad")))
    verifier = MicroVerifier([MicroModel(Manifest.load(write_manifest(tmp_path)))])
    asyncio.run(verifier.start())
    assert verifier.wake_words == []


def test_a_replacement_that_does_not_load_keeps_the_last_good_model(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(micro, "validate", lambda content: calls.append(content))
    monkeypatch.setattr(micro, "score", lambda content, data: ([0.99] * 5, 3))
    model = MicroModel(Manifest.load(write_manifest(tmp_path, model=b"good")))
    model.load()

    monkeypatch.setattr(micro, "validate", lambda content: (_ for _ in ()).throw(ModelError("bad")))
    (tmp_path / "nestor.tflite").write_bytes(b"broken, and longer")
    assert model.judge(pcm(100)).accepted
    assert model._content == b"good"


def test_judged_before_listed_as_custom(tmp_path):
    verifier, _ = _verifier(tmp_path, Judgement(False, 0.1, 30))
    composite = CompositeVerifier([verifier, CustomVerifier(parse_wake_words([NESTOR]))])
    verdict = asyncio.run(composite.verify(VerifyRequest(NESTOR, wake_word_audio_ms=100), pcm(100), True))
    assert not verdict.accepted


# ----------------------------------------------------------------------
# Through a run, down to the clip


async def _run(app, start):
    server = TestServer(app)
    await server.start_server()
    try:
        async with ClientSession() as session:
            async with session.ws_connect(server.make_url("/run")) as websocket:
                await websocket.send_json(start.to_json())
                await websocket.send_bytes(pcm(start.wake_word_audio_ms + 500))
                await websocket.send_json({"type": "audio-end"})
                return [json.loads(m.data) async for m in websocket if m.type.name == "TEXT"]
    finally:
        await server.close()


def test_a_refused_detection_is_kept_with_the_judge_s_measures(tmp_path):
    # The run sends the audio past the detection at once: one look is enough.
    verifier, _ = _verifier(tmp_path, Judgement(False, 0.66, 1500))
    capture = CaptureStore(tmp_path / "captures", [w.id for w in verifier.wake_words])
    start = RunStart(satellite_id=SATELLITE, wake_word_phrase=NESTOR, wake_word_audio_ms=1500)

    events = asyncio.run(_run(build_app(verifier, "Voice", "0", capture=capture), start))

    assert events[0]["type"] == "wake-word-rejected"
    assert events[0]["wake_word_output"]["reason"] == micro.REASON
    [clip] = sorted((tmp_path / "captures").rglob("*.json"))
    meta = json.loads(clip.read_text())
    assert meta["outcome"] == "rejected"
    assert meta["judge"]["peak"] == 0.66
    assert meta["judge"]["cutoff"] == 0.97


# ----------------------------------------------------------------------
# Replacing the model over the drain API


async def _call(app, method, path, data=None, headers=None):
    server = TestServer(app)
    await server.start_server()
    try:
        async with ClientSession() as session:
            async with session.request(method, server.make_url(path), data=data, headers=headers) as response:
                return response.status, await response.json()
    finally:
        await server.close()


def test_the_model_is_replaced_and_judges_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(micro, "validate", lambda content: None)
    model = MicroModel(Manifest.load(write_manifest(tmp_path, model=b"old")))
    model.load()
    app = drain.make_app(None, "s3cret", [model])
    auth = {"Authorization": "Bearer s3cret"}

    status, answer = asyncio.run(
        _call(app, "POST", "/model", b"new model", {**auth, "X-Model-Version": "run22"})
    )
    assert status == 200 and answer["ok"]
    assert (tmp_path / "nestor.tflite").read_bytes() == b"new model"
    assert model._content == b"new model"

    status, info = asyncio.run(_call(drain.make_app(None, "s3cret", [model]), "GET", "/model", headers=auth))
    assert info["version"] == "run22"
    assert info["sha256"] == model.sha256
    assert info["wake_word"] == NESTOR


def test_a_model_that_does_not_load_is_refused_and_nothing_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(micro, "validate", lambda content: None)
    model = MicroModel(Manifest.load(write_manifest(tmp_path, model=b"old")))
    model.load()
    monkeypatch.setattr(micro, "validate", lambda content: (_ for _ in ()).throw(ModelError("no")))

    status, answer = asyncio.run(_call(drain.make_app(None, None, [model]), "POST", "/model", b"junk"))

    assert status == 400 and "refused" in answer["error"]
    assert (tmp_path / "nestor.tflite").read_bytes() == b"old"
    assert list(tmp_path.glob("*.incoming")) == []


def test_without_a_judge_there_is_no_model_route(tmp_path):
    status, _ = asyncio.run(_call_raw(drain.make_app(tmp_path), "GET", "/model"))
    assert status == 404


async def _call_raw(app, method, path):
    server = TestServer(app)
    await server.start_server()
    try:
        async with ClientSession() as session:
            async with session.request(method, server.make_url(path)) as response:
                return response.status, await response.read()
    finally:
        await server.close()


# ----------------------------------------------------------------------
# A real model, when one is given


@pytest.mark.skipif(
    not os.environ.get("MICRO_TEST_MANIFEST"), reason="no model given (MICRO_TEST_MANIFEST)"
)
def test_a_real_model_scores_silence_as_nothing():
    model = MicroModel(Manifest.load(Path(os.environ["MICRO_TEST_MANIFEST"])))
    model.load()
    assert not model.judge(pcm(1500)).accepted
