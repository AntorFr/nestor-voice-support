"""The decoders every wake word shares: one process per decoder group.

The processes are scripted: what is tested is which graphs each is asked
for, and that a verification asks them all at once.
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice.kaldi import pool  # noqa: E402
from voice.kaldi.config import DecoderConfig  # noqa: E402

DECODE_SECONDS = 0.1


class Process:
    """A resident decoder process, scripted."""

    started: list["Process"] = []

    def __init__(self, daemon_bin, model, tools, decoder, entries):
        self.entries = entries
        self.asked = []
        self.running = False
        self.stopped = False

    async def start(self):
        self.running = True
        Process.started.append(self)

    async def stop(self):
        self.stopped = True

    async def decode(self, wav_path, tags=None):
        self.asked.append(tags)
        await asyncio.sleep(DECODE_SECONDS)
        return {name: ((1.0, 10), []) for name in tags}


async def start(monkeypatch, tmp_path, graph_dirs):
    monkeypatch.setattr(pool, "_DecoderProcess", Process)
    Process.started = []
    daemon = tmp_path / "verify_decoderd"
    daemon.write_bytes(b"")
    return await pool.maybe_start_shared_decoder(daemon, None, graph_dirs, None, DecoderConfig())


async def test_one_process_per_group_holds_that_group_for_every_wake_word(monkeypatch, tmp_path):
    graph_dirs = {"okay_nabu": Path("/g/okay_nabu"), "hey_jarvis": Path("/g/hey_jarvis")}
    shared = await start(monkeypatch, tmp_path, graph_dirs)

    assert [group for _, group in shared.processes] == [("kw", "bg"), ("prefix", "kwc")]
    first, second = Process.started
    assert [name for name, _, _ in first.entries] == [
        "okay_nabu_kw", "okay_nabu_bg", "hey_jarvis_kw", "hey_jarvis_bg",
    ]
    assert [name for name, _, _ in second.entries] == [
        "okay_nabu_prefix", "okay_nabu_kwc", "hey_jarvis_prefix", "hey_jarvis_kwc",
    ]
    assert (second.entries[1][1], second.entries[1][2]) == ("kwc", Path("/g/okay_nabu"))


async def test_a_wake_word_is_decoded_by_both_processes_at_once(monkeypatch, tmp_path):
    shared = await start(monkeypatch, tmp_path, {"okay_nabu": Path("/g/a"), "hey_jarvis": Path("/g/b")})
    first, second = Process.started

    began = time.perf_counter()
    results = await shared.view("hey_jarvis").decode_all(Path("window.wav"))
    elapsed = time.perf_counter() - began

    assert sorted(results) == ["bg", "kw", "kwc", "prefix"]
    assert first.asked == [("hey_jarvis_kw", "hey_jarvis_bg")]
    assert second.asked == [("hey_jarvis_prefix", "hey_jarvis_kwc")]
    assert elapsed < 1.5 * DECODE_SECONDS  # side by side, not one after the other


async def test_stopping_stops_every_process(monkeypatch, tmp_path):
    shared = await start(monkeypatch, tmp_path, {"okay_nabu": Path("/g/a")})
    await shared.stop()
    assert all(process.stopped for process in Process.started)
