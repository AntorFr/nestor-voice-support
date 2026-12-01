"""The confusable graph's search cap: its own, far above the others'."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from voice.kaldi import pool  # noqa: E402
from voice.kaldi.config import ConfigError, DecoderConfig  # noqa: E402

WAKE_YAML = Path(__file__).parent.parent / "wake.yaml"


def test_the_confusable_graph_has_a_cap_of_its_own():
    decoder = DecoderConfig()
    assert decoder.confusable_max_active == 1500
    assert "--max-active=700" in decoder.args("kw")
    assert "--max-active=1500" in decoder.args("kwc")
    assert "--max-active=700" not in decoder.args("kwc")


def test_the_confusable_graph_keeps_its_own_beam():
    """The others' narrower beam let 10 more near misses through on it."""
    decoder = DecoderConfig()
    assert decoder.beam == 8.0
    assert decoder.confusable_beam == 10.0
    assert "--beam=8.0" in decoder.args("kw")
    assert "--beam=10.0" in decoder.args("kwc")
    assert "--beam=8.0" not in decoder.args("kwc")


def test_a_confusable_beam_narrower_than_the_others_is_refused():
    with pytest.raises(ConfigError):
        DecoderConfig.from_dict({"beam": 10.0, "confusable_beam": 8.0})


def test_no_cap_at_all_is_still_possible():
    decoder = DecoderConfig.from_dict({"confusable_max_active": 0})
    assert not [arg for arg in decoder.args("kwc") if arg.startswith("--max-active")]


@pytest.mark.parametrize("cap", [-1, 500])
def test_a_cap_below_the_others_is_refused(cap):
    """At 700 it let "okay nebula" through a third of the time."""
    with pytest.raises(ConfigError):
        DecoderConfig.from_dict({"confusable_max_active": cap})


def test_the_shipped_config_sets_it():
    # The decoder section alone: the whole config wants the model in place.
    decoder = DecoderConfig.from_dict(yaml.safe_load(WAKE_YAML.read_text())["decoder"])
    assert decoder.confusable_max_active == 1500
    assert (decoder.beam, decoder.confusable_beam) == (8.0, 10.0)
    assert decoder.groups == (("kw", "bg", "prefix", "kwc"),)


def test_the_resident_decoder_is_told(monkeypatch, tmp_path):
    started = {}
    (tmp_path / "graph_kwc").mkdir()
    (tmp_path / "graph_kwc" / "words.txt").write_text("<eps> 0\n")

    async def create_subprocess_exec(*args, **kwargs):
        started["args"] = args
        stdout = SimpleNamespace(readline=lambda: asyncio.sleep(0, b"READY\n"))
        return SimpleNamespace(stdout=stdout, stderr=None, returncode=None)

    monkeypatch.setattr(pool.asyncio, "create_subprocess_exec", create_subprocess_exec)
    model = SimpleNamespace(online_conf="online.conf", final_mdl="final.mdl")
    tools = SimpleNamespace(extended_env={})
    entries = (
        ("okay_nabu_prefix", "prefix", tmp_path),
        ("okay_nabu_kwc", "kwc", tmp_path),
    )
    process = pool._DecoderProcess(Path("decoderd"), model, tools, DecoderConfig(), entries)
    asyncio.run(process.start())

    args = started["args"]
    assert "--max-active=700" in args
    assert "--beam=8.0" in args
    assert "--uncapped-max-active=1500" in args
    assert "--uncapped-beam=10.0" in args
    assert "--uncapped-graphs=okay_nabu_kwc" in args
