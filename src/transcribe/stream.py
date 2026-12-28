"""Live streams: LocalAgreement-2 over a rolling buffer, plus the websocket glue.

StreamState is pure (no asyncio): feed it PCM, run a pass about once a second,
and it returns ``{"partial": ...}`` / ``{"final": ...}`` events.

Each pass decodes the buffer with word timestamps; words are kept in absolute
stream time. The pass's leading words that re-decode committed words are
dropped (see ``_fresh``). A word of the remainder becomes final when the
previous pass agrees on it (compared case-folded with punctuation stripped;
the final carries the newer pass's text).

After a committed sentence end (``.``, ``?``, ``!``) the buffer is cut a little
after that word (Whisper ends sentence-final words early; see ``_cut_after``)
and the next sentence chooses its language again; so does an overflow commit,
which keeps the buffer within ``max_buffer_s``.

A second of speech is often not enough to tell its language, so with a
preferred language the choice stays open until the evidence is good (see
``_settled``). Until then the words are only partials, in the preferred language.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from functools import partial

import numpy as np

from transcribe.engine import Engine, Guess
from transcribe.languages import choose

SAMPLE_RATE = 16000
PASS_EVERY = SAMPLE_RATE  # samples of new audio between passes
MARGIN = 0.12  # seconds: a re-decoded word's start moves less than this
CUT_PAD = 0.3  # most audio kept past a sentence-final word's reported end
CUT_GAP = 0.05  # least room left before the next word when padding a cut
SURE = 0.8  # probability at which the fallback language is believed at once
ENOUGH_SPEECH_S = 5.0  # speech after which the likeliest language is believed
PAUSE_S = 2.0  # silence after which an unsettled utterance waits no longer
LANGUAGE = re.compile(r"[a-z]{2,3}")
_CLOSERS = "\"'»”’)]"


@dataclass
class _Word:
    text: str
    start: float  # absolute stream seconds
    end: float


def _norm(word: str) -> str:
    return "".join(c for c in word.casefold() if not unicodedata.category(c).startswith("P"))


def _ends_sentence(word: str) -> bool:
    return word.rstrip(_CLOSERS).endswith((".", "?", "!"))


def _overlap(a: _Word, b: _Word) -> float:
    return min(a.end, b.end) - max(a.start, b.start)


def _join(words: list[_Word]) -> str:
    return " ".join(w.text for w in words)


class StreamState:
    def __init__(self, preferred: str | None, fallback: str, forced: str | None,
                 max_buffer_s: float = 30.0):
        self.preferred, self.fallback, self.forced = preferred, fallback, forced
        self._max = int(max_buffer_s * SAMPLE_RATE)
        self._clear()

    def _clear(self) -> None:
        self._odd = b""
        self._audio = np.zeros(0, dtype=np.float32)
        self._offset = 0.0  # stream time of the buffer's first sample
        self._new = 0  # samples fed since the last pass
        self._language: str | None = None  # held for the current sentence
        self._open = False  # the last pass could not settle the language
        self._decoded_in: str | None = None  # language of the last decode
        self._committed: list[_Word] = []  # committed words still near the buffer
        self._tail: _Word | None = None  # sentence-final word the buffer was cut after
        self._prev: list[_Word] = []  # last pass's unconfirmed words
        self._partial = ""
        self._queued: list[dict] = []  # events produced by feed()

    @property
    def buffer_start(self) -> float:
        return self._offset

    @property
    def buffer_seconds(self) -> float:
        return len(self._audio) / SAMPLE_RATE

    def feed(self, pcm: bytes) -> None:
        data = self._odd + pcm
        n = len(data) - len(data) % 2
        self._odd = data[n:]
        if not n:
            return
        samples = np.frombuffer(data[:n], dtype="<i2").astype(np.float32) / 32768.0
        self._audio = np.concatenate([self._audio, samples])
        self._new += len(samples)
        over = len(self._audio) - self._max
        if over > 0:
            self._overflow(self._offset + over / SAMPLE_RATE)

    def ready_for_pass(self) -> bool:
        return self._new >= PASS_EVERY

    def run_pass(self, engine: Engine) -> list[dict]:
        events, self._queued = self._queued, []
        self._new = 0
        language = self._window_language(engine)
        if language is None:
            return events
        current = self._hypothesis(engine, language)
        agreed = 0
        while (agreed < min(len(self._prev), len(current))
               and _norm(self._prev[agreed].text) == _norm(current[agreed].text)):
            agreed += 1
        if self._open:
            agreed = 0  # maybe the wrong language: nothing is final yet
        self._prev = current[agreed:]
        if agreed:
            self._commit(current[:agreed], events)
        self._emit_partial(events)
        return events

    def flush(self, engine: Engine) -> list[dict]:
        events, rest = self._queued, self._prev
        if (self._new or self._open) and len(self._audio):
            language = self._window_language(engine, ending=True)
            if language is not None:
                rest = self._hypothesis(engine, language)
        if rest:
            events.append({"final": _join(rest)})
        self._clear()
        return events

    # -- internals ---------------------------------------------------------
    def _window_language(self, engine: Engine, ending: bool = False) -> str | None:
        """The sentence's language; None when there is no audio or speech.
        ``ending``: no more audio will come to settle it."""
        if self.forced:
            return self.forced
        if not len(self._audio):
            return None
        if self._language is None:
            guess = engine.guess(self._audio)
            if not guess.language:
                return None
            self._language = self._settled(guess, ending or guess.pause_s >= PAUSE_S)
            self._open = self._language is None
            language = self._language or self.preferred
            if language != self._decoded_in:
                self._prev = []  # words heard in another language do not count
            return language
        return self._language

    def _settled(self, guess: Guess, complete: bool = False) -> str | None:
        """The language to hold, or None while the evidence is too thin to leave
        the preferred one. Short speech is often taken for some third language,
        seldom surely for the fallback. ``complete``: waiting brings no more."""
        language = choose(guess.language, self.preferred, self.fallback)
        if (self.preferred is None or language == self.preferred
                or (guess.language == self.fallback and guess.probability >= SURE)
                or guess.speech_s >= ENOUGH_SPEECH_S):
            return language
        if complete:
            return self.fallback if guess.language == self.fallback else self.preferred
        return None

    def _hypothesis(self, engine: Engine, language: str) -> list[_Word]:
        """This pass's words after the committed ones, in stream time."""
        result = engine.decode(self._audio, language, None, word_timestamps=True)
        self._decoded_in = language
        words = [_Word(w.text.strip(), self._offset + w.start, self._offset + w.end)
                 for seg in result.segments for w in seg.words if w.text.strip()]
        return self._fresh(words)

    def _fresh(self, words: list[_Word]) -> list[_Word]:
        """Drop the words of this pass that re-decode committed ones.

        Each word is judged on its own, in order. It is a re-decode when:

        1. a committed word with the same text starts less than ``MARGIN``
           from it (the usual case: the same word, re-timed by jitter; a real
           repetition such as "no no" starts a word's length later);
        2. its middle lies inside a committed word (a re-spelling, "25" heard
           again as "twenty five", or a re-decode re-timed past ``MARGIN``),
           unless that committed word was already re-heard by its text
           earlier in this pass: then the word is new audio that the
           committed word's stretched end had covered ("pane" ... "e vino");
        3. it ends before the last committed word starts (older committed
           audio still in the buffer); or
        4. it is the sentence-final word just cut after, heard again from its
           leftover tail at the buffer's start (see ``_commit``).
        """
        if not self._committed:
            return words
        last = self._committed[-1]
        reheard: list[_Word] = []  # committed words this pass re-heard by text
        fresh = []
        for w in words:
            same = [c for c in self._committed
                    if _norm(c.text) == _norm(w.text) and abs(w.start - c.start) < MARGIN]
            if same:
                reheard.append(min(same, key=lambda c: abs(w.start - c.start)))
                continue
            middle = (w.start + w.end) / 2
            inside = next((c for c in self._committed if c.start <= middle < c.end), None)
            if inside is not None and not any(c is inside for c in reheard):
                if _norm(inside.text) == _norm(w.text):
                    reheard.append(inside)
                continue
            if w.end <= last.start:
                continue
            if (self._tail is not None and _norm(w.text) == _norm(self._tail.text)
                    and w.start < self._offset + CUT_PAD):
                continue
            fresh.append(w)
        return fresh

    def _commit(self, words: list[_Word], events: list[dict]) -> None:
        events.append({"final": _join(words)})
        self._committed += words
        ends = [i for i, w in enumerate(words) if _ends_sentence(w.text)]
        if ends:
            word, following = words[ends[-1]], words[ends[-1] + 1:] + self._prev
            self._cut(self._cut_after(word, following))
            # Backstop for a pad too short to clear the word's tail. When the
            # next word has the same text it is a real repetition ("No. No").
            repeated = bool(following) and _norm(following[0].text) == _norm(word.text)
            self._tail = None if repeated else word
            self._next_sentence()
        self._committed = ([w for w in self._committed if w.end > self._offset]
                           or self._committed[-1:])

    def _cut_after(self, word: _Word, following: list[_Word]) -> float:
        """Where to cut after a sentence-final word. Whisper reports its end
        early, and a cut there leaves its tail to be heard again as the whole
        word, so pad the cut by up to ``CUT_PAD``, stopping ``CUT_GAP`` short
        of the next word (or the buffer's end). A next word that starts before
        the reported end means the end is stretched: cut at that start."""
        nxt = following[0].start if following else self._offset + self.buffer_seconds
        if nxt < word.end:
            return max(nxt, word.start)
        return max(word.end, min(word.end + CUT_PAD, nxt - CUT_GAP))

    def _next_sentence(self) -> None:
        if not self.forced:
            self._language = None

    def _emit_partial(self, events: list[dict]) -> None:
        text = _join(self._prev)
        if text != self._partial:
            self._partial = text
            events.append({"partial": text})

    def _overflow(self, need: float) -> None:
        """Buffer too long: commit the oldest unconfirmed words, cut after them."""
        upto = next((i for i, w in enumerate(self._prev) if w.end >= need), None)
        taken = self._prev if upto is None else self._prev[:upto + 1]
        self._prev = self._prev[len(taken):]
        if taken:
            self._commit(taken, self._queued)
        self._cut(need if upto is None else taken[-1].end)
        self._tail = None
        self._next_sentence()
        self._emit_partial(self._queued)

    def _cut(self, at: float) -> None:
        """Drop the audio before stream time ``at``."""
        n = int(round((at - self._offset) * SAMPLE_RATE))
        n = max(0, min(n, len(self._audio)))
        self._audio = self._audio[n:]
        self._offset += n / SAMPLE_RATE


# -- websocket glue ---------------------------------------------------------

class _BadFrame(Exception):
    pass


def _parse_text(text: str | None) -> dict:
    try:
        obj = json.loads(text or "")
    except ValueError:
        raise _BadFrame()
    if not isinstance(obj, dict):
        raise _BadFrame()
    return obj


async def _close(ws, code: int) -> None:
    try:
        await ws.close(code)
    except Exception:
        pass  # the client is already gone


async def serve_stream(ws, engine: Engine, scheduler, *, preferred: str | None,
                       fallback: str, idle_s: float) -> int:
    """Run one accepted stream to its end; returns the close code."""
    sid = uuid.uuid4().hex
    inbox = bytearray()
    wake, stop = asyncio.Event(), asyncio.Event()
    state: StreamState | None = None
    last_audio = time.monotonic()

    async def passes():
        while not stop.is_set():
            if inbox:
                state.feed(bytes(inbox))
                inbox.clear()
            if not state.ready_for_pass():
                wake.clear()
                await wake.wait()
                continue
            events = await scheduler.submit_pass(sid, partial(state.run_pass, engine))
            for event in events or ():  # None: replaced, wait for the next pass
                await ws.send_json(event)

    pass_task: asyncio.Task | None = None
    try:
        while True:
            timeout = idle_s - (time.monotonic() - last_audio)
            if timeout <= 0:
                break  # idle: flush and close
            recv = asyncio.ensure_future(ws.receive())
            waiting = {recv} if pass_task is None else {recv, pass_task}
            done, _ = await asyncio.wait(waiting, timeout=timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            if recv not in done:
                recv.cancel()
                if pass_task is not None and pass_task in done:
                    pass_task.result()  # raises: the pass failed
                continue
            msg = recv.result()
            if msg["type"] == "websocket.disconnect":
                return msg.get("code") or 1005
            if msg.get("text") is not None:
                try:
                    obj = _parse_text(msg["text"])
                    if state is None:
                        forced = obj.get("language")
                        if forced is not None and (not isinstance(forced, str)
                                                   or not LANGUAGE.fullmatch(forced)):
                            raise _BadFrame()
                except _BadFrame:
                    await _close(ws, 1007)
                    return 1007
                if state is None:
                    state = StreamState(preferred, fallback, forced)
                    pass_task = asyncio.create_task(passes(), name=f"stream-pass-{sid}")
                if obj.get("end") is True:
                    break
            elif msg.get("bytes") is not None:
                if state is None:
                    state = StreamState(preferred, fallback, None)
                    pass_task = asyncio.create_task(passes(), name=f"stream-pass-{sid}")
                inbox.extend(msg["bytes"])
                last_audio = time.monotonic()
                wake.set()

        if pass_task is not None:
            stop.set()
            wake.set()
            await pass_task
            pass_task = None
        if state is not None:
            state.feed(bytes(inbox))
            for event in await scheduler.submit_pass(sid, partial(state.flush, engine)) or ():
                await ws.send_json(event)
        await ws.send_json({"done": True})
        await _close(ws, 1000)
        return 1000
    finally:
        if pass_task is not None:
            pass_task.cancel()
            await asyncio.wait({pass_task})  # reap it; our own cancellation still propagates
            if not pass_task.cancelled():
                pass_task.exception()  # retrieved, so asyncio never logs it
        scheduler.forget_stream(sid)
