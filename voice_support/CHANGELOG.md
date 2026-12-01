# Changelog

## Unreleased

- Wake words are verified in well under half the time on slower machines, so
  a satellite no longer runs into the Voice PE's own 2 s deadline for a
  verdict and gives up on a real wake word. On a Home Assistant Green, 81
  recorded wake words took a median 0.79 s instead of 1.32 s, and 0.86 s
  instead of 2.09 s for the slowest tenth; 18 of them took over 1.8 s
  before, none now. The Kaldi decode searches its four graphs side by side,
  keeping only the best path of each; its search for confusables has a cap
  of 1500 active states instead of none, and the other searches are a
  little narrower; and Parakeet places the wake word while Kaldi is still
  deciding. The decoders take no more memory than before, about 90 MB.
- When two satellites hear one wake word at once, the one that heard it
  better is decoded first, and Parakeet checks it first. On a Home
  Assistant Green, with the nearer one 50 ms behind the other, it answered
  in a median 1.16 s and in at most 1.63 s, against 1.42 s and 1.80 s in
  the order they arrived. The other satellite is told another one answered
  as soon as it does, instead of when its own check is over, and finding
  the end of the command no longer holds up the app while it does: on a
  Green, both together had made the farther satellite miss its 2 s and show
  a red ring.
- "Okay Nabu" is accepted as "NAB-oo", "NAH-boo" or "nuh-BOO", and no longer
  refused as the made-up rivals "naboo", "nahbu", "nabou" and "nabby". British
  speakers were refused a third of the time, mostly as `confusable: 'naboo'`
  or `'nabby'`. On the Wake Word Collective's English-speaking recordings,
  92.5% of British wake words are now accepted instead of 65.5%, 93.1% of
  American ones instead of 73.0%, and 93.8% of Australian and New Zealand
  ones instead of 64.7%.
- A run Home Assistant hangs up on while Parakeet is placing or
  second-guessing its wake word keeps the model until that call is done,
  instead of the next run's call starting beside it. Two at once on a
  Home Assistant Green slowed both, so a run cut off at the satellite's
  deadline could make the next one miss it too.
- When several satellites hear one wake word, the one that heard it best
  answers, not the first one verified. A satellite is checked straight away
  only if it heard the wake word better than every one already being checked,
  so the nearest no longer waits behind every other one for the decoder, and
  most of the others are told another satellite answered without their audio
  being decoded. If the satellite that heard it best refuses it, the next best
  is checked, unless the first heard it clearly better (6 dB).

## 0.2.1

- Runs on x86-64 CPUs without AVX2, such as the Dell Optiplex 990's Sandy
  Bridge: pysilero-vad 3.4.0 required AVX2, FMA and F16C and crashed the app
  at startup without them. 3.4.1 picks its instructions at runtime.
- A wake word rejected as `confusable` names the word that beat it in the
  log: "okay nabu: rejected (confusable: 'naruto')".

## 0.2.0

- A second opinion from Parakeet's CTC head on a wake word Kaldi refused as
  not the wake word (`prefix` or `last`): of the wake words the detector
  caught on the office-multicap corpus, 91% are now accepted instead of 69%.
  The model (174 MB) is downloaded the first time the app starts.
- Speech-to-text now starts where Parakeet's CTC head finds the wake phrase
  ending, so a command said straight after the wake word keeps its first
  word more often.
- The Kaldi decoder no longer gets out of step when a run ends while its
  wake word is being verified, which made every later verdict the previous
  one's; a decode that fails no longer refuses the wake word.

## 0.1.0

- First release. Home Assistant's `voice_support` integration streams a whole
  interaction's audio over a websocket, and the app answers three things: was
  that really the wake word, where does the command begin, and where does it
  end.
