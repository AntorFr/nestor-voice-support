# Voice Support

A second opinion on what your voice satellites hear.

A satellite's wake word detector is a small classifier running on every frame
of audio, on a microcontroller, tuned to fire cheaply — because a device that
misses its name is worse than one that occasionally answers the television.
Home Assistant's own end-of-command detection is a handful of thresholds over
the same stream. Both are what fits where they run.

This app is the other half of that trade. Home Assistant streams it a whole
interaction's audio, and it answers three questions: was that really the wake
word, where does the command begin, and where does it end.

It has no interface and nothing to configure. Install it, and Home Assistant
finds it.

## What it needs from Home Assistant

The wake word is only second-guessed when all of this is true, and nothing
breaks when it isn't:

- the satellite sends the audio it buffered before the detection — on ESPHome
  devices, wake word audio;
- the app has a model for that wake word (`GET /info` says which);
- the `voice_support` integration is set up, which the Supervisor arranges when
  the app starts.

Otherwise the detection stands exactly as the device reported it. Finding the
end of the command needs none of that, and happens for every run.

## How a run goes

```
HA  -> text    {"type": "run-start", "wake_word_phrase": "okay nabu", "wake_word_audio_ms": 1000, ...}
HA  -> binary  16 kHz 16-bit mono PCM, continuously
HA  -> text    {"type": "audio-end"}
app -> text    {"type": "wake-word-end", "wake_word_output": {"wake_word_audio_ms": 1000}}
app -> text    {"type": "stt-vad-start", "timestamp": 1840}
app -> text    {"type": "stt-vad-end", "timestamp": 4120}
```

One websocket per run, on `/run`. [PROTOCOL.md](PROTOCOL.md) is the whole
agreement: every message, and the rules that are not messages — reading audio
separately from making sense of it, who gets to end the command, and what each
failure falls back to.

The events back are Home Assistant's own pipeline events, so nothing in
between has to translate them. `wake_word_audio_ms` is where the wake phrase
ends, which is already where speech-to-text starts.

## Was it the wake word

Kaldi re-decodes the 1.4 s before the detection against the wake phrase,
free speech, the phrase without its last word, and its confusables
(`wake.yaml`), and refuses on any of three tests: `prefix` and `last` (is
this the wake word or just speech) and `confusable` ("okay nabu" or "okay
now"). On its own it is too strict for some voices: on the office-multicap
corpus (four Voice PEs, six speakers, the detector at 0.40) it verified 69%
of the wake words the detector caught, and 25% of a child's.

A `prefix` or `last` refusal gets a second opinion from Parakeet's CTC head
(`voice/wake_ratio.py`, from voice-incubator): how much worse "okay nabu"
explains the pre-roll than ordinary speech does, per frame, with near misses
as rivals. Below the wake word's threshold the refusal is overturned. A
`confusable` refusal stands: telling "nabu" from "now" needs Kaldi's
lexicon. With it, 91% of those wake words were verified, the child's 88%; of
near misses the detector fired on ("okay natalie", "okay now", synthesized
in a room) 21.9% got through against Kaldi's 10.1%, and of 1.5 s windows of
overheard speech and television 0.29% against 0.19%.

## Which satellite answers

Several satellites in earshot of one person open one run each for the same
wake word. Verifying them all, first come first served, put the nearest
satellite behind every other one at the decoder, and Home Assistant then let
the first one accepted take the wake word. Now the runs of one wake word that
arrive within 1 s of each other are one utterance (`voice/arbitration.py`,
from voice-incubator). The satellite that heard it furthest above its
background answers, and the rest are told `answered_elsewhere`, most without
being decoded.

How far above the background is the 90th percentile of the wake word audio's
20 ms frame levels minus the 10th, in dB. A run is verified as soon as it
arrives if it heard the wake word better than every run already in the
running. The first one always does: holding it for satellites that may never
come would slow every wake word in a home with one. A clearer run that
arrives meanwhile starts at once too, and its verdict decides. A run that
heard it worse than one already being verified waits, and is decoded only if
that one is refused. With satellites arriving in an order that has nothing to
do with distance, N of them start about 1 + 1/2 + ... + 1/N decodes, not N.

A refusal passes the turn to the next clearest still waiting, unless the
refusing satellite heard it 6 dB clearer than the rest, in which case nobody
answers. Every run has its answer within 1.5 s, inside Home Assistant's 2 s
deadline.

In a test with two Voice PEs in one room, arrivals came 16–70 ms apart, and
the farther one arrived first 3 times in 7. Back when a clearer run waited
for the one being verified, those three took 416–490 ms to reach a verdict
against about 290 ms otherwise.

One info line per decision names every satellite, its clarity and how long
after the first it arrived. That spread is what would justify holding the
first run briefly, if nearer satellites turn out to arrive too late.

The level is measured on the audio Home Assistant sends. From an ESPHome
satellite that is the channel its speech-to-text asks for: the non-enhanced
one for Home Assistant Cloud, which wants neither noise suppression nor
automatic gain, and the enhanced one otherwise, whose gain control flattens
how near the talker was.

## Where the command begins

The detection is a poor place to start speech-to-text: the detector fires as
the short pause after the wake word ends, so a command said straight after
it loses its first word ("turn on the ceiling light" heard as "on the
ceiling light"). Parakeet's CTC head finds the wake phrase again, as
voice-incubator does to split a call, given 0.3 s past the detection, and
speech-to-text starts there -- never earlier than 20 ms after Kaldi's own
end of the phrase. Measured with Parakeet's transducer starting cold at the
cut, of commands after accepted wake words:

| cut              | first word intact | first word lost | a stray word first |
| ---------------- | ----------------- | --------------- | ------------------ |
| the detection    | 77%               | 16%             | 7%                 |
| Kaldi's end      | 77%               | 11%             | 12%                |
| placed (default) | 81%               | 12%             | 7%                 |

`--split kaldi` and `--split none` send the others.

## The model it downloads

The second opinion and the placement need Parakeet TDT-CTC 110M's encoder and
CTC head (int8, about 174 MB; NVIDIA's, CC-BY-4.0), which the app downloads
the first time it starts, checks against their SHA-256, and keeps in
`/data/models` (`var/models` outside the Supervisor, or `--models-dir`). Until
then it verifies with Kaldi alone and starts speech-to-text just after
Kaldi's end of the phrase. `--no-ctc` keeps it that way.

## Where the command ends

Silero VAD and microVAD run on the same audio and the louder of the two is
believed, because each is deaf to things the other hears: a child's commands,
loud and clear to speech-to-text, were 0.3 s of speech to Silero and left the
command unstarted for 15 s, where microVAD heard a third of them as speech.
microVAD in turn hears more of what is not speech.

Two things come from the wake word audio, which the app has in hand because
the whole run is streamed to it. Silero hears the command raised to a level it
can work with when the wake word was quiet, and it hears the wake word first —
started cold at the split it scored a command said straight after the wake
word ~0.4, where it had heard speech all along ~0.8. Only the detector's copy
is touched; the audio Home Assistant holds is as it came.

Home Assistant sends the silence the person's voice activity sensitivity asks
for, and the app adds a constant to it: that number is calibrated against Home
Assistant's own segmenter, and against these two detectors the same wait is
longer. The three choices keep their spacing, which is the part that has to
survive — it is a promise about how long someone may pause, not a tuning of
this detector.

## The verifier

Kaldi, vendored in [voice/kaldi](voice/kaldi): four grammar-constrained
decodes of one acoustic model — the wake phrase, free background speech, the phrase minus its
last word, and the phrase's known confusables. The wake word is accepted when
the phrase beats background on its prefix _and_ on its last word, and no
confusable beats it by much. Those are three separate decisions and they fail
separately: "okay now" loses on the last word, "okay naruto" on the confusable
margin.

`wake.yaml` is where the phrases, confusables, pronunciations and thresholds
live, with the measurements behind each number.

The code is a copy of [wyoming-wake-kaldi][]'s, not a dependency on it. That
project is a Wyoming server, and this app does not speak Wyoming to it -- it
reached past the server into internals nobody promised to keep. Dropping the
server left code that imports nothing but the standard library and PyYAML, so
there is no package to install and no Wyoming to carry. A copy under a name of
its own also cannot be shadowed by an installed or editable copy of the
original, which is a failure that looks like a wrong answer rather than an
import error. `voice/kaldi/__init__.py` says what was changed.

### The retry

A detector that fires before the speaker has finished leaves the last phoneme
outside the window, and the thresholds are then applied to a truncated phrase.
When the alignment puts the end of the phrase hard against the end of the
window, that is what happened, and the window slides forward over audio from
after the detection.

Only then. Measured across four speakers in the experimental app, sliding
_always_ cost two of them (-1.4 and -2.8 points) what it gained the one being
truncated; sliding only on a pinned split gained +3.8 and +0.7 and took nothing
from anyone. Audio for the whole run is already arriving, so this is the app
waiting rather than asking Home Assistant for anything.

### How long it takes

The Voice PE gives up on a verdict 2 s after it starts streaming, and the run
reaches the app a little after that. On a Home Assistant Green (4x
Cortex-A55), from the run's first audio to the verdict, over 81 recorded wake
word windows with the 0.3 s after the detection arriving in real time: a
median 0.79 s, 0.86 s for the slowest tenth, 1.03 s at most. The same windows
took 1.32 s, 2.09 s and 3.16 s before the changes below, and 18 of the 81
took longer than 1.8 s.

- **The Kaldi decode** is about 0.26 s of that on the Green (0.44 s at most).
  One process, shared by every wake word, runs the neural net once (about
  70 ms) and each of the four graph searches in a thread of its own, keeping
  only the best path rather than a lattice (Kaldi's `FasterDecoder`). In two
  processes with lattices it took 0.57 s, and in one 0.82 s; costs and
  alignments came out the same. The decoders take 90 MB resident.
- **The searches are narrowed**: the confusable search is capped at 1500
  active states (`decoder.confusable_max_active`) instead of none, 17% off;
  the other three have a beam of 8 instead of 10 (`decoder.beam`), another
  9%. The confusable search keeps a beam of 10 (`decoder.confusable_beam`):
  at 8 it accepted 106 of 787 near misses, against 96.
- **Parakeet's encoder**, about 0.34 s a slice on the Green, runs beside the
  decode rather than after it, for the second opinion's window and for
  placement's. Placement reads from 1.5 s before the detection, so it needs
  nothing from Kaldi until it scores.
- **When two satellites are verified at once**, the one that heard the wake
  word better goes first at the decoder and at Parakeet: it is the one that
  answers. Two satellites 50 ms apart, the later one nearer: the nearer one's
  verdict took a median 1.16 s, 1.32 s for the slowest tenth and 1.63 s at
  most, against 1.42, 1.68 and 1.80 s in arrival order, and 1.64, 2.16 and
  2.82 s before the decoder's threads.

Tried and dropped, for changing nothing: compiling the decoder and Kaldi's
search for the A55 (`-O3 -mcpu=cortex-a55`), a decoder typed for the graphs'
`ConstFst`, and taking the best path without determinizing a lattice. The
search is bound by memory, not by instructions. A 1.2 s window saved 7% and
changed 305 of 7,042 verdicts both ways; the confusables were measured
against 1.4 s. Also dropped: a `max_active` below 500 (300 refused 0.2% more
wake words, 200 0.8% more), splitting the confusables across graphs searched
side by side (slower: each repeats the filler loop), and two copies of the
decoder for two satellites (the Green's four cores are already busy).

On a desktop x86 the decode is about 20 ms, and an accepted wake word waits
mostly for the 0.3 s past the detection that placement reads.

## Failing open

Every failure path accepts the detection: an app that is down, slow, confused,
or has no model for the wake word. Wrongly accepting costs one unwanted
command; wrongly refusing costs a device that no longer answers its name. Only
a verifier that ran and said no refuses, or another satellite that heard the
same wake word better and answers it.

The same holds for the command's end. An app that stops answering mid-run
leaves Home Assistant's own segmenter to find it, because one app going away
must not leave a command that never ends.

## Building

The Kaldi and OpenFST binaries and the acoustic model are ~255 MB that no
package index serves, so they are staged before the image is built:

```bash
script/stage_build [path to a wyoming-wake-kaldi checkout]
```

The decoder daemon is built from the vendored source against those binaries.
Without it every decode spawns its own Kaldi process, which works: on one
window of "okay nabu", 42 ms with the daemon against roughly 200 ms without.

```bash
bash voice/kaldi/decoderd/build.sh "$PWD/local/wake-kaldi-tools"
```

An image built without any of this still builds and still runs. It reports no
wake words, and Home Assistant never asks it anything.

## Running it while working on it

The app is an ordinary server, so it does not have to be an app to be used.
Run it from a checkout:

```bash
python3 -m voice --port 10900 --wake-config wake.yaml --train-dir var/wake-train
```

and add it in Home Assistant from **Settings → Devices & services → Add
integration → Voice**, which asks for a host and port when there is no
Supervisor to install an app from. Without `local/` staged it will start and
report no wake words, which is enough to exercise everything but the decode.

For a development tree, `local/wake-kaldi-tools` and `local/wake-kaldi-models`
can be symlinks into a wyoming-wake-kaldi checkout rather than copies.
`script/stage_build` makes real copies, which is what a Docker build needs.

## Tests

```bash
python3 -m pytest
```

[wyoming-wake-kaldi]: https://github.com/OHF-Voice/wyoming-wake-kaldi
