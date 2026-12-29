# Language of live streams: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans.

**Goal:** live dictation stays in the preferred language unless there is good evidence for another.
**Architecture:** the engine reports how sure it is; `StreamState` keeps a section's language open until the evidence is clear.
**Spec:** `docs/superpowers/specs/2026-12-28-stream-language-design.md`
**Branch:** `fix/stream-language`. When work starts, this plan is saved in `docs/superpowers/plans/2026-12-28-stream-language.md`.

**Constraints**
- Each step writes a failing test first. All tests pass on Python 3.11 and 3.13 before each commit.
- Limits: probability 0.8, 5 seconds of speech. No new setting, no protocol change.
- Recordings of people stay out of the repository.

## Task 1: the engine says how sure it is

Files: `src/transcribe/engine.py`, `tests/fakes.py`, `tests/test_engine.py`

- [x] Add `Guess(language: str, probability: float, speech_s: float)` and `Engine.guess(audio) -> Guess`.
- [x] Test: silence gives `Guess("", 0.0, 0.0)`; `speech_s` counts only what the voice detector hears.
- [x] `detect(audio)` returns `guess(audio).language`, so clips behave as before.
- [x] `FakeEngine.guess` is certain by default (1.0), so today's stream tests still describe today's behaviour. Commit.

## Task 2: streams wait for good evidence

Files: `src/transcribe/stream.py`, `tests/test_stream_agreement.py`, `docs/stream-protocol.md`, `CHANGELOG.md`

- [x] Test each row of the design's table, with 0.79 and 0.80, and with 4.9 and 5.0 seconds of speech.
- [x] Test an open section: only `partial` is sent, and a full stop doesn't cut the audio.
- [x] Test settling: on Italian, the finals follow in that same pass; on English, the provisional Italian words are dropped.
- [x] Test the stream ending while open: Italian (first planned: English if it was the best guess).
- [x] Test the 30-second cut while open: the oldest words become final, and the next section starts open.
- [x] Test what must not change: language set by the app, no preferred language, preferred same as fallback.
- [x] Write the code. Update the protocol page, and add one changelog line under Fixed. Commit.

## Task 3: real speech

Scripts and recordings stay in the temporary folder.

- [x] Replay your recording with `small` on the CPU and `large-v3` on the AMD card: no pass in English.
- [x] Replay an English recording: English within two passes. Replay both joined: each part in its own language. (Seen: when the speaker changes language without a sentence end, the first few words can still come out in the old language, because the language is held until the sentence ends.)
- [x] Try at least 10 Italian and 10 English speakers from a public speech collection. Report every wrong switch, and change the limits only if the numbers call for it.
- [x] One fresh reviewer checks the whole branch. Fix what matters.
- [ ] Ask you about merging (done), then separately about releasing v0.3.0.

## Review focus

- An English sentence in an Italian meeting must still come out in English.
- Text already sent as `final` must never change or appear twice when the language settles.
- Long unclear audio, such as music or noise, must not stop finals for ever.
- A pause before a short word must not count as evidence.
- The extra checks must not make a slow computer fall behind.

**How to build it:** I recommend doing it myself in this session with one independent review at the end ("native"), because the two code tasks are small and the second depends directly on the first.
