"""Custom wake words, keeping their audio, and handing it over."""

import asyncio
import io
import json
import sys
import tarfile
import wave
from pathlib import Path

import pytest
from aiohttp import ClientSession
from aiohttp.test_utils import TestServer

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice import drain  # noqa: E402
from voice.__main__ import _split  # noqa: E402
from voice.capture import Capture, CaptureStore, device_name  # noqa: E402
from voice.custom import (  # noqa: E402
    ACCEPTED_UNJUDGED,
    CompositeVerifier,
    CustomVerifier,
    parse_wake_words,
)
from voice.protocol import RunStart, WakeWordInfo, ms_to_bytes  # noqa: E402
from voice.server import build_app  # noqa: E402
from voice.verify import NoVerifier, Verdict, Verifier, VerifyRequest  # noqa: E402

NESTOR = "Ok Nestor / Dis Nestor"
NESTOR_ID = "ok_nestor__dis_nestor"
"""What Home Assistant makes of NESTOR when it compares it with ``/info``."""

SATELLITE = "assist_satellite.voice_office_satellite_assist"


def pcm(ms: int, value: int = 0) -> bytes:
    sample = int(value).to_bytes(2, "little", signed=True)
    return sample * (ms_to_bytes(ms) // 2)


class StockVerifier(Verifier):
    """Stands in for the bundled verifier: knows Okay Nabu, says what it is
    told to."""

    def __init__(self, verdict=None, fail_start=False):
        self.verdict = verdict or Verdict(accepted=True)
        self.fail_start = fail_start
        self.seen = []

    @property
    def wake_words(self):
        return [WakeWordInfo(id="okay_nabu", phrase="okay nabu")]

    async def start(self):
        if self.fail_start:
            raise RuntimeError("no model")

    async def verify(self, request, pcm_data, final):
        self.seen.append(request.wake_word_phrase)
        return self.verdict


class JudgingVerifier(CustomVerifier):
    """A custom wake word with a verdict of its own, for the paths a future
    judge will take."""

    def __init__(self, words, verdict):
        super().__init__(words)
        self.verdict = verdict

    async def verify(self, request, pcm_data, final):
        return self.verdict


async def _run(app, start, command_ms=0):
    server = TestServer(app)
    await server.start_server()
    try:
        async with ClientSession() as session:
            async with session.ws_connect(server.make_url("/run")) as websocket:
                await websocket.send_json(start.to_json())
                await websocket.send_bytes(pcm(start.wake_word_audio_ms, 1000))
                if command_ms:
                    await websocket.send_bytes(pcm(command_ms, -1000))
                await websocket.send_json({"type": "audio-end"})
                return [
                    json.loads(message.data)
                    async for message in websocket
                    if message.type.name == "TEXT"
                ]
    finally:
        await server.close()


async def _get(app, path):
    server = TestServer(app)
    await server.start_server()
    try:
        async with ClientSession() as session:
            async with session.get(server.make_url(path)) as response:
                return await response.json()
    finally:
        await server.close()


def _clips(root: Path):
    return sorted((root / "triggered").rglob("*.wav"))


# ----------------------------------------------------------------------
# Naming custom wake words


def test_the_id_is_what_home_assistant_compares():
    words = parse_wake_words([NESTOR])
    assert words == [WakeWordInfo(id=NESTOR_ID, phrase=NESTOR)]


def test_phrases_are_kept_once_and_blanks_dropped():
    words = parse_wake_words([NESTOR, " ", "ok nestor / dis nestor", "Hey Toto"])
    assert [w.id for w in words] == [NESTOR_ID, "hey_toto"]


def test_the_environment_holds_several_phrases():
    assert _split(f"{NESTOR} ; Hey Toto;") == [NESTOR, "Hey Toto"]
    assert _split(None) == []


# ----------------------------------------------------------------------
# One app, two kinds of wake word


def test_info_announces_both_kinds():
    verifier = CompositeVerifier([StockVerifier(), CustomVerifier(parse_wake_words([NESTOR]))])
    info = asyncio.run(_get(build_app(verifier, "Voice", "0"), "/info"))
    assert info["wake_words"] == [
        {"id": "okay_nabu", "phrase": "okay nabu"},
        {"id": NESTOR_ID, "phrase": NESTOR},
    ]


def test_each_wake_word_goes_to_the_verifier_that_knows_it():
    stock = StockVerifier(Verdict(accepted=False, reason="last"))
    verifier = CompositeVerifier([stock, CustomVerifier(parse_wake_words([NESTOR]))])

    nabu = asyncio.run(verifier.verify(VerifyRequest("okay nabu"), b"", True))
    nestor = asyncio.run(verifier.verify(VerifyRequest(NESTOR), b"", True))

    assert (nabu.accepted, nabu.reason) == (False, "last")
    assert (nestor.accepted, nestor.reason) == (True, ACCEPTED_UNJUDGED)
    assert stock.seen == ["okay nabu"]


def test_a_verifier_that_fails_to_start_takes_only_its_own_wake_words():
    verifier = CompositeVerifier(
        [StockVerifier(fail_start=True), CustomVerifier(parse_wake_words([NESTOR]))]
    )
    asyncio.run(verifier.start())
    assert [w.id for w in verifier.wake_words] == [NESTOR_ID]


def test_no_verifier_is_left_out():
    verifier = CompositeVerifier([NoVerifier(), CustomVerifier(parse_wake_words([NESTOR]))])
    assert [w.id for w in verifier.wake_words] == [NESTOR_ID]


def test_a_custom_wake_word_is_accepted_where_the_satellite_put_it():
    verifier = CompositeVerifier([StockVerifier(), CustomVerifier(parse_wake_words([NESTOR]))])
    start = RunStart(satellite_id=SATELLITE, wake_word_phrase=NESTOR, wake_word_audio_ms=1500)
    events = asyncio.run(_run(build_app(verifier, "Voice", "0"), start))
    assert events == [
        {
            "type": "wake-word-end",
            "wake_word_output": {"wake_word_phrase": NESTOR, "wake_word_audio_ms": 1500},
        }
    ]


# ----------------------------------------------------------------------
# Keeping the audio


def test_an_accepted_custom_wake_word_is_kept_up_to_the_detection(tmp_path):
    words = parse_wake_words([NESTOR])
    verifier = CompositeVerifier([StockVerifier(), CustomVerifier(words)])
    capture = CaptureStore(tmp_path, [w.id for w in words])
    start = RunStart(satellite_id=SATELLITE, wake_word_phrase=NESTOR, wake_word_audio_ms=1500)

    asyncio.run(_run(build_app(verifier, "Voice", "0", capture=capture), start, command_ms=800))

    [clip] = _clips(tmp_path)
    assert clip.parent.name == "voice_office_satellite_assist"
    with wave.open(str(clip)) as wav:
        assert (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) == (16000, 2, 1)
        # The window ends at the detection: none of the command is kept
        assert wav.getnframes() == 16 * 1500
        assert set(wav.readframes(wav.getnframes())[::2]) == {1000 & 0xFF}

    meta = json.loads(clip.with_suffix(".json").read_text())
    assert meta["kind"] == "triggered"
    assert meta["source"] == "wake_word_audio"
    assert meta["outcome"] == "accepted"
    assert meta["wake_word_phrase"] == NESTOR
    assert meta["satellite_id"] == SATELLITE
    assert meta["duration_s"] == 1.5

    [line] = (tmp_path / "index.jsonl").read_text().splitlines()
    assert json.loads(line)["path"] == str(clip)


def test_a_rejected_detection_is_kept_with_its_reason(tmp_path):
    words = parse_wake_words([NESTOR])
    verifier = JudgingVerifier(words, Verdict(accepted=False, reason="confusable"))
    capture = CaptureStore(tmp_path, [w.id for w in words])
    start = RunStart(satellite_id=SATELLITE, wake_word_phrase=NESTOR, wake_word_audio_ms=1500)

    asyncio.run(_run(build_app(verifier, "Voice", "0", capture=capture), start))

    [clip] = _clips(tmp_path)
    meta = json.loads(clip.with_suffix(".json").read_text())
    assert (meta["outcome"], meta["reason"]) == ("rejected", "confusable")


def test_stock_wake_words_are_not_kept(tmp_path):
    words = parse_wake_words([NESTOR])
    verifier = CompositeVerifier([StockVerifier(), CustomVerifier(words)])
    capture = CaptureStore(tmp_path, [w.id for w in words])
    start = RunStart(satellite_id=SATELLITE, wake_word_phrase="okay nabu", wake_word_audio_ms=1500)

    asyncio.run(_run(build_app(verifier, "Voice", "0", capture=capture), start))

    assert _clips(tmp_path) == []


def test_the_tail_keeps_audio_past_the_detection(tmp_path):
    store = CaptureStore(tmp_path, [NESTOR_ID], tail_ms=300)
    path = store.save(
        Capture(NESTOR, SATELLITE, 1000, "accepted", None, pcm(1000) + pcm(2000))
    )
    with wave.open(str(path)) as wav:
        assert wav.getnframes() == 16 * 1300


def test_windows_too_short_or_unplaced_are_not_kept(tmp_path):
    store = CaptureStore(tmp_path, [NESTOR_ID])
    assert store.save(Capture(NESTOR, SATELLITE, 300, "accepted", None, pcm(2000))) is None
    assert store.save(Capture(NESTOR, SATELLITE, 0, "accepted", None, pcm(2000))) is None
    assert _clips(tmp_path) == []


def test_device_names_are_safe_directory_names():
    assert device_name(SATELLITE) == "voice_office_satellite_assist"
    assert device_name(None) == "unknown"
    assert device_name("assist_satellite.../../etc") == "etc"


# ----------------------------------------------------------------------
# Handing the audio over


def _keep(store, ms=1000):
    return store.save(Capture(NESTOR, SATELLITE, ms, "accepted", None, pcm(ms)))


async def _drain(root, token=None, headers=None, calls=()):
    server = TestServer(drain.make_app(root, token))
    await server.start_server()
    results = []
    try:
        async with ClientSession(headers=headers or {}) as session:
            for method, path, body in calls:
                async with session.request(method, server.make_url(path), json=body) as response:
                    payload = await response.read()
                    results.append((response.status, payload))
    finally:
        await server.close()
    return results


def test_drain_lists_pulls_and_deletes_only_what_was_acknowledged(tmp_path):
    store = CaptureStore(tmp_path, [NESTOR_ID])
    first, second = _keep(store), _keep(store)

    [(status, listing), (_, archive), (_, acked)] = asyncio.run(
        _drain(
            tmp_path,
            calls=[
                ("GET", "/captures", None),
                ("GET", "/captures/pull.tar", None),
                ("POST", "/captures/ack", {"ids": [first.stem, "gone_already"]}),
            ],
        )
    )

    assert status == 200
    assert {c["id"] for c in json.loads(listing)["captures"]} == {first.stem, second.stem}

    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        names = set(tar.getnames())
        manifest = json.load(tar.extractfile("manifest.json"))
    assert sorted(manifest["ids"]) == sorted([first.stem, second.stem])
    assert f"captures/triggered/{first.parent.name}/{first.name}" in names

    assert json.loads(acked) == {"removed": 1, "requested": 2}
    assert not first.exists() and not first.with_suffix(".json").exists()
    assert second.exists()


def test_drain_prunes_emptied_directories_but_not_its_root(tmp_path):
    store = CaptureStore(tmp_path, [NESTOR_ID])
    clip = _keep(store)
    asyncio.run(_drain(tmp_path, calls=[("POST", "/captures/ack", {"ids": [clip.stem]})]))
    assert not (tmp_path / "triggered").exists()
    assert tmp_path.is_dir()


@pytest.mark.parametrize(
    ("headers", "status"),
    [(None, 401), ({"Authorization": "Bearer wrong"}, 401), ({"Authorization": "Bearer s3cret"}, 200)],
)
def test_drain_asks_for_its_token(tmp_path, headers, status):
    [(got, _)] = asyncio.run(
        _drain(tmp_path, token="s3cret", headers=headers, calls=[("GET", "/captures", None)])
    )
    assert got == status


def test_drain_refuses_an_acknowledgement_it_cannot_read(tmp_path):
    [(status, _)] = asyncio.run(
        _drain(tmp_path, calls=[("POST", "/captures/ack", {"ids": "all"})])
    )
    assert status == 400
