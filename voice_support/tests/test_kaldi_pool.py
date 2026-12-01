"""The decoders every wake word shares: one process per decoder group.

The processes are mostly scripted: what is tested is which graphs each is
asked for, and that a verification asks them all at once.
"""

import asyncio
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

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


TWO = DecoderConfig(groups=(("kw", "bg"), ("prefix", "kwc")))


async def start(monkeypatch, tmp_path, graph_dirs, decoder=TWO):
    monkeypatch.setattr(pool, "_DecoderProcess", Process)
    Process.started = []
    daemon = tmp_path / "verify_decoderd"
    daemon.write_bytes(b"")
    return await pool.maybe_start_shared_decoder(daemon, None, graph_dirs, None, decoder)


async def test_by_default_one_process_holds_every_graph_of_every_wake_word(monkeypatch, tmp_path):
    graph_dirs = {"okay_nabu": Path("/g/okay_nabu"), "hey_jarvis": Path("/g/hey_jarvis")}
    shared = await start(monkeypatch, tmp_path, graph_dirs, DecoderConfig())

    (process,) = Process.started
    assert [name for name, _, _ in process.entries] == [
        "okay_nabu_kw", "okay_nabu_bg", "okay_nabu_prefix", "okay_nabu_kwc",
        "hey_jarvis_kw", "hey_jarvis_bg", "hey_jarvis_prefix", "hey_jarvis_kwc",
    ]
    results = await shared.view("okay_nabu").decode_all(Path("window.wav"))
    assert sorted(results) == ["bg", "kw", "kwc", "prefix"]
    assert process.asked == [
        ("okay_nabu_kw", "okay_nabu_bg", "okay_nabu_prefix", "okay_nabu_kwc")
    ]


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


CHATTY_DAEMON = """\
import sys
print("READY", flush=True)
for request in sys.stdin:
    sys.stderr.write("WARNING (verify_decoderd) something Kaldi says\\n" * 2000)
    sys.stderr.flush()
    print("OK bg 1.5 10", flush=True)
"""


async def test_a_decoder_that_talks_on_stderr_keeps_answering(monkeypatch, tmp_path):
    """Nobody reading its stderr, it would block once the pipe filled (64 KB)
    and every decode after that would time out."""
    monkeypatch.setattr(pool, "_DECODE_TIMEOUT", 2.0)
    daemon = tmp_path / "verify_decoderd"
    daemon.write_text(f"#!{sys.executable}\n" + CHATTY_DAEMON)
    daemon.chmod(0o755)
    model = SimpleNamespace(online_conf="online.conf", final_mdl="final.mdl")
    tools = SimpleNamespace(extended_env=dict(os.environ))
    process = pool._DecoderProcess(daemon, model, tools, DecoderConfig(), (("bg", "bg", tmp_path),))
    await process.start()
    try:
        for _ in range(4):  # about 100 KB on stderr each
            assert await process.decode(Path("window.wav")) == {"bg": ((1.5, 10), [])}
    finally:
        await process.stop()
