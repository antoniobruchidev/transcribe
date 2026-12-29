# The language of live streams: design

**Intent.** Live dictation in the preferred language must not turn into English
because of a guess made on the first second of speech.

**Goals.** Speech in the preferred language stays in it from the first word.
Speech in the fallback language is still recognised, sentence by sentence.

**Non-goals.** Clips (they are judged whole), streams whose first frame sets the
language, setups without a preferred language: none of these change. No new
setting and no change to the stream protocol.

## What we measured

A 60-second Italian recording that starts with "ok", preferred language `it`,
played as a live stream: `small` on a CPU decoded 24 of 52 passes as English,
`large-v3` on a GPU 56 of 59. With the language set to `it`: none.

The language is chosen on the first pass, after 1 to 2 seconds, and kept until a
sentence ends or the 30-second buffer is cut. On pieces of that recording the
right language came first in 5 of 18 (`small`) and 9 of 18 (`large-v3`) at 1
second, and in 17 and 18 of 18 at 5 seconds. The wrong guesses were mostly other
languages, which the rule turns into English. Italian never scored above 0.58 as
English; English pieces of 1 to 5 seconds never scored below 0.86 (one speaker
for each language).

## Approaches

1. **Switch only on good evidence (chosen).** Start in the preferred language
   and keep checking until the evidence is clear.
2. Wait for 5 seconds of speech before choosing: simple, but every section
   starts late.
3. Let the client set the language: exists already, but a meeting that mixes two
   languages needs the rule.

## Design

A section is the audio from one language choice to the next, as today. While its
language is open, every pass guesses again on the whole section:

| The guess | What happens |
|---|---|
| No speech | nothing, as today |
| The preferred language | settled: preferred |
| The fallback, probability 0.8 or more | settled: fallback |
| Anything else, 5 seconds of speech or more | settled by today's rule: fallback |
| Anything else, less speech | open: decoded in the preferred language |

- Seconds of speech are counted by the voice detector, with pauses of a quarter
  of a second or more left out, so silence does not count as evidence.
- While the language is open, words are sent only as `partial`. Nothing becomes
  `final` and the buffer is not cut at a sentence end. Once settled on the
  preferred language, the words of the previous pass count towards agreement, so
  the finals follow at once. Settled on the fallback, they are dropped, as today
  when the language changes.
- After a pause of 2 seconds nothing more will come soon, so an open language is
  settled on the preferred one. (Added after the review: a short unclear
  word followed by silence would have waited for the 30-second cut.)
- If the stream ends while the language is open, the preferred language is used.
  (Changed after measuring more voices: using the fallback when it was the best
  guess turned 12 of 240 short Italian pieces into English with `small`, and 4 of
  240 with `large-v3`. Now none; instead 3 and 1 of 116 short English pieces stay
  in Italian, all with 1 second of audio.)
- If the buffer is cut at 30 seconds while the language is open, the oldest words
  become final, as today.
- When the preferred language is also the fallback there is nothing to choose:
  the first guess that hears speech settles it.
- The engine gets a way to report the language with its probability and the
  seconds of speech; clips keep using the language alone.
- Cost: one more language check per pass while the language is open.

**Accepted.** In unclear cases finals come up to about 5 seconds of speech later.
A third language is shown as text in the preferred language until it settles. Two
short sentences in different languages can be judged together. A very short
English utterance ("thank you") can come out in the preferred language.

## Checks

- Unit tests with scripted guesses for every row of the table, the stream's end,
  the 30-second cut, and the three cases that must not change.
- Replays of the Italian recording with `small` on the CPU and `large-v3` on the
  GPU: no pass in English. An English recording: English within two passes.
  Italian and English joined: each part in its own language.
- More voices, from public recordings of several speakers in both languages,
  to check the 0.8 and 5-second limits before merging. Done with 20 Italian and
  17 English speakers reading aloud: Italian never scored above 0.75 as English.
  In continuous speech `large-v3` started 60 of 60 Italian sections right and
  `small` 57 of 60; both got all 29 English ones.
