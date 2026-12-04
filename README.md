# Nestor Voice Support

A fork of [Voice Support][upstream], the app that gives Home Assistant a
second opinion on what voice satellites hear, extended for **custom wake
words**: the ones its verifier cannot pronounce (another language, another
phrase), such as a home-trained [microWakeWord][mww] model.

Home Assistant asks a satellite for the audio from just before it woke up
only when the app announces *every* wake word active on that satellite. The
upstream app announces Okay Nabu, Hey Jarvis and Hey Mycroft, in English, so
a satellite running a custom model is left alone. This fork announces the
custom ones too, judges them with their own model, and keeps their audio to
train the next model on.

- [voice_support/README.md](voice_support/README.md) — how the app works, and the measurements behind it
- [voice_support/PROTOCOL.md](voice_support/PROTOCOL.md) — what Home Assistant and the app say to each other
- [voice_support/DOCS.md](voice_support/DOCS.md) — what a user sees

## What the fork adds

- **A microWakeWord judge** (`voice/micro.py`). Given the manifest ESPHome
  reads for a model (`type: micro`, the TFLite file beside it), the app
  announces that manifest's `wake_word` and verifies each detection by
  running the model over the window the satellite sent, with the device's
  rule: the running mean of the last `sliding_window_size` scores reaching
  `probability_cutoff`. A satellite can then detect at a lower cutoff and
  leave the final word to the app, which applies the stricter one. Before
  refusing, the judge listens 300 ms past the detection, since a lower
  cutoff fires earlier in the word.
- **Custom wake words without a judge**, named by the phrase the satellite
  reports. They are announced and accepted as the satellite reported them.
- Both kinds still go through arbitration (of several satellites that heard
  it, the clearest answers) and endpointing.
- **Capture** of their wake word audio: the window the satellite fired on,
  16 kHz 16-bit mono WAV, with a JSON sidecar saying what became of the
  detection (`accepted`, `rejected` and why, and the judge's scores). Stock
  wake words are never kept.
- A **drain API**, on a port of its own, to pull the clips and delete them
  once received, and to replace a judge's model without a restart
  (`voice_support/voice/drain.py` documents the routes).
- A **non-root** standalone image, published to
  `ghcr.io/antorfr/nestor-voice-support`.

Everything else is upstream's, unchanged: the stock wake words are verified
exactly as upstream verifies them.

## Configuration

| Option | Environment | Default | |
|---|---|---|---|
| `--judge-model MANIFEST` | `JUDGE_MODELS` | none | A microWakeWord manifest, its model beside it. Repeatable; the variable holds several, separated by `;` |
| `--judge-cutoff P` | `JUDGE_CUTOFF` | the manifest's | Overrides `probability_cutoff` for every judge |
| `--judge-window N` | `JUDGE_WINDOW` | the manifest's | Overrides `sliding_window_size` for every judge |
| `--judge-extra-ms MS` | `JUDGE_EXTRA_MS` | `300` | How far past the detection a judge listens before refusing |
| `--custom-wake-word PHRASE` | `CUSTOM_WAKE_WORDS` | none | Announced and accepted unjudged. Repeatable; separated by `;` |
| `--captures-dir DIR` | `CAPTURES_DIR` | unset: nothing kept | Where clips are written, and what the drain API serves |
| `--capture-tail-ms MS` | `CAPTURE_TAIL_MS` | `0` | Audio kept past the detection |
| `--drain-port PORT` | `DRAIN_PORT` | `8788` | Served when clips are kept or a judge is loaded |
| — | `DRAIN_TOKEN` | none | Bearer token the drain API requires; environment only, so it never shows in a process list |

A custom phrase must be spelled as the satellite reports it; case, spaces,
dashes and punctuation do not matter (`Ok Nestor / Dis Nestor` is announced
as `ok_nestor__dis_nestor`). A judge takes it from its manifest, so giving it
the manifest the satellites are built with keeps the two in step. A judge
whose model does not load is left out and its wake word not announced:
satellites then detect as they would without the app.

⚠️ A satellite that lowers its cutoff when the app asks for wake word audio
relies on the app to refuse what that lets through. Give such a satellite's
wake word a judge: announced without one, every detection is accepted.

```sh
docker run -d -p 10900:10900 -p 8788:8788 -v voice-data:/data \
  -e JUDGE_MODELS=/data/model/nestor.json \
  -e CAPTURES_DIR=/data/captures -e DRAIN_TOKEN=change-me \
  ghcr.io/antorfr/nestor-voice-support:latest --no-mdns
```

`/data` also keeps the downloaded speech model across restarts. In Home
Assistant, turn on **Settings → System → Labs → Next-generation voice**, then
add **Voice support** under **Settings → Devices & services** with the app's
host and port.

## Privacy

The clips are recordings of the people in the house. They stay in
`CAPTURES_DIR` until the drain API hands them over; give it a token. The
port Home Assistant uses carries microphone audio unencrypted: keep it on a
trusted network, as upstream says.

This repository holds no recordings, no models and no addresses, and must
not: clips, models and deployment settings live outside it. The tests that
need a real model run only when `MICRO_TEST_MANIFEST` names one.

## Releases

- A push to `main` runs the tests and builds no image.
- A tag `vX.Y.Z` publishes `:X.Y.Z`, `:X.Y`, `:X` and `:latest`, for amd64
  and arm64, with a GitHub release. A pre-release tag (`vX.Y.Z-beta.1`)
  publishes amd64 alone.
- A manual run of the workflow builds the branch it is run on, as
  `:<branch>` and `:sha-<commit>` (amd64).

## Keeping up with upstream

The fork's changes are new files (`micro.py`, `custom.py`, `capture.py`,
`drain.py` and their tests) and small hooks in `server.py`, `__main__.py` and the
`Dockerfile`, so that rebasing stays cheap:

```sh
git fetch upstream && git rebase upstream/main
```

## Local build

```sh
docker build -t local/app-voice-support voice_support                          # the app
docker build --target standalone -t local/app-voice-support-sa voice_support   # standalone
```

The Kaldi and OpenFST binaries and the acoustic model are fetched by the
build itself, from the [rhasspy-speech][assets] dataset and pinned to a
revision, so the build context stays small and every build — a release, CI,
somebody's laptop — gets the same bytes.

Running the app _outside_ Docker still needs them staged by hand:

```sh
voice_support/script/stage_build [path to a wyoming-wake-kaldi checkout]
```

The build is two stages. The first has the whole Kaldi tree and uses it once,
to build the decoding graphs for every wake word in `wake.yaml` and the
resident decoder. The second keeps only what the decoder links and opens —
about 62 MB of the 250 MB staged — so the image carries no compiler, no Kaldi
binaries, no OpenFST and no training FSTs.

The trade is that **the wake words are fixed at build time**: adding one means
editing `wake.yaml` and rebuilding, not restarting.

## Running it while working on it

```sh
cd voice_support && python3 -m voice --port 10900 --wake-config wake.yaml --train-dir var/wake-train
```

Then add it in Home Assistant from **Settings → Devices & services → Add
integration → Voice**, which asks for a host and port when there is no
Supervisor to install an app from.

## Tests

```sh
cd voice_support && python3 -m pytest
```

[assets]: https://huggingface.co/datasets/rhasspy/rhasspy-speech
[upstream]: https://github.com/OHF-Voice/app-voice-support
[mww]: https://github.com/OHF-Voice/micro-wake-word
