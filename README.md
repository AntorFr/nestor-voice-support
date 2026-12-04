# Nestor Voice Support

A fork of [Voice Support][upstream], the app that gives Home Assistant a
second opinion on what voice satellites hear, extended for **custom wake
words**: the ones its verifier cannot pronounce (another language, another
phrase), such as a home-trained [microWakeWord][mww] model.

Home Assistant asks a satellite for the audio from just before it woke up
only when the app announces *every* wake word active on that satellite. The
upstream app announces Okay Nabu, Hey Jarvis and Hey Mycroft, in English, so
a satellite running a custom model is left alone. This fork announces the
custom ones too, and keeps their audio to train the next model on.

- [voice_support/README.md](voice_support/README.md) — how the app works, and the measurements behind it
- [voice_support/PROTOCOL.md](voice_support/PROTOCOL.md) — what Home Assistant and the app say to each other
- [voice_support/DOCS.md](voice_support/DOCS.md) — what a user sees

## What the fork adds

- **Custom wake words**, named by the phrase the satellite reports (the
  `wake_word` of its model manifest). They are announced in `/info` and
  accepted as the satellite reported them: there is no judge for them yet.
  Their runs still go through arbitration (of several satellites that heard
  it, the clearest answers) and endpointing.
- **Capture** of their wake word audio: the window the satellite fired on,
  16 kHz 16-bit mono WAV, with a JSON sidecar saying what became of the
  detection (`accepted`, `rejected` and why). Stock wake words are never
  kept.
- A **drain API**, on a port of its own, to pull the clips and delete them
  once received (`voice_support/voice/drain.py` documents the routes).
- A **non-root** standalone image, published to
  `ghcr.io/antorfr/nestor-voice-support`.

Everything else is upstream's, unchanged: the stock wake words are verified
exactly as upstream verifies them.

## Configuration

| Option | Environment | Default | |
|---|---|---|---|
| `--custom-wake-word PHRASE` | `CUSTOM_WAKE_WORDS` | none | Repeatable; the variable holds several, separated by `;` |
| `--captures-dir DIR` | `CAPTURES_DIR` | unset: nothing kept | Where clips are written, and what the drain API serves |
| `--capture-tail-ms MS` | `CAPTURE_TAIL_MS` | `0` | Audio kept past the detection |
| `--drain-port PORT` | `DRAIN_PORT` | `8788` | Served only when clips are kept |
| — | `DRAIN_TOKEN` | none | Bearer token the drain API requires; environment only, so it never shows in a process list |

The phrase must be spelled as the satellite reports it; case, spaces, dashes
and punctuation do not matter (`Ok Nestor / Dis Nestor` is announced as
`ok_nestor__dis_nestor`).

```sh
docker run -d -p 10900:10900 -p 8788:8788 -v voice-data:/data \
  -e CUSTOM_WAKE_WORDS="Ok Nestor / Dis Nestor" \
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
not: clips, models and deployment settings live outside it.

## Releases

- A push to `main` runs the tests and builds no image.
- A tag `vX.Y.Z` publishes `:X.Y.Z`, `:X.Y`, `:X` and `:latest`, for amd64
  and arm64, with a GitHub release. A pre-release tag (`vX.Y.Z-beta.1`)
  publishes amd64 alone.
- A manual run of the workflow builds the branch it is run on, as
  `:<branch>` and `:sha-<commit>` (amd64).

## Keeping up with upstream

The fork's changes are new files (`custom.py`, `capture.py`, `drain.py` and
their tests) and small hooks in `server.py`, `__main__.py` and the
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
