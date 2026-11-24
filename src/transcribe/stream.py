"""Live streams: LocalAgreement-2 over a rolling buffer, plus the websocket glue.

StreamState is pure (no asyncio): feed it PCM, run a pass about once a second,
and it returns ``{"partial": ...}`` / ``{"final": ...}`` events. A word becomes
final when two consecutive passes agree on it (compared case-folded with
punctuation stripped; the final carries the newer pass's text).

Approximation: decode gives segment-level times only, so the buffer is cut at
segment ends. After a sentence end is committed, the cut is made at the end of
the latest segment that holds a sentence end and is committed in full (a
segment that still holds unconfirmed words is not cut, so no word is lost).
Committed words still inside the buffer are matched to the next pass by count.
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

from transcribe.engine import Engine, Result
from transcribe.languages import choose

SAMPLE_RATE = 16000
PASS_EVERY = SAMPLE_RATE  # samples of new audio between passes
LANGUAGE = re.compile(r"[a-z]{2,3}")
_CLOSERS = "\"'»”’)]"


@dataclass
class _Word:
    text: str
    seg: int
    seg_end: float  # seconds from the start of the buffer


def _norm(word: str) -> str:
    return "".join(c for c in word.casefold() if not unicodedata.category(c).startswith("P"))


def _ends_sentence(word: str) -> bool:
    return word.rstrip(_CLOSERS).endswith((".", "?", "!"))


def _words_of(result: Result) -> list[_Word]:
    return [_Word(w, i, seg.end) for i, seg in enumerate(result.segments)
            for w in seg.text.split()]


def _join(words: list[_Word]) -> str:
    return " ".join(w.text for w in words)


class StreamState:
    def __init__(self, preferred: str | None, fallback: str, forced: str | None,
                 max_buffer_s: float = 30.0):
        self.preferred, self.fallback, self.forced = preferred, fallback, forced
        self._max = int(max_buffer_s * SAMPLE_RATE)
        self._odd = b""
        self._audio = np.zeros(0, dtype=np.float32)
        self._new = 0  # samples fed since the last pass
        self._language: str | None = None  # held for the current sentence window
        self._words: list[_Word] = []  # last hypothesis over the buffer
        self._done = 0  # leading words of the buffer already sent as final
        self._partial = ""
        self._queued: list[dict] = []  # events produced by feed()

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
            self._overflow(over / SAMPLE_RATE)

    def ready_for_pass(self) -> bool:
        return self._new >= PASS_EVERY

    def run_pass(self, engine: Engine) -> list[dict]:
        events, self._queued = self._queued, []
        self._new = 0
        language = self._window_language(engine)
        if language is None:
            return events
        words = _words_of(engine.decode(self._audio, language, None))
        previous, current = self._words[self._done:], words[self._done:]
        agreed = 0
        while (agreed < min(len(previous), len(current))
               and _norm(previous[agreed].text) == _norm(current[agreed].text)):
            agreed += 1
        if agreed:
            events.append({"final": _join(current[:agreed])})
        self._words, self._done = words, self._done + agreed
        self._cut_after_sentence()
        self._emit_partial(events)
        return events

    def flush(self, engine: Engine) -> list[dict]:
        events, self._queued = self._queued, []
        words = self._words
        if self._new and len(self._audio):
            language = self._window_language(engine)
            if language is not None:
                words = _words_of(engine.decode(self._audio, language, None))
        rest = words[self._done:]
        if rest:
            events.append({"final": _join(rest)})
        self._audio = np.zeros(0, dtype=np.float32)
        self._odd, self._new, self._words, self._done = b"", 0, [], 0
        self._partial, self._language = "", None
        return events

    # -- internals ---------------------------------------------------------
    def _window_language(self, engine: Engine) -> str | None:
        """The sentence window's language; None when there is no audio or speech."""
        if self.forced:
            return self.forced
        if not len(self._audio):
            return None
        if self._language is None:
            detected = engine.detect(self._audio)
            if not detected:
                return None
            self._language = choose(detected, self.preferred, self.fallback)
        return self._language

    def _emit_partial(self, events: list[dict]) -> None:
        text = _join(self._words[self._done:])
        if text != self._partial:
            self._partial = text
            events.append({"partial": text})

    def _cut_after_sentence(self) -> None:
        cut, has_end = None, False
        for i, w in enumerate(self._words[:self._done]):
            has_end = has_end or _ends_sentence(w.text)
            last_of_seg = i + 1 == len(self._words) or self._words[i + 1].seg != w.seg
            if last_of_seg:
                if has_end:
                    cut = w.seg_end
                has_end = False
        if cut is not None:
            self._trim(cut)
            self._language = None  # the next sentence chooses again

    def _overflow(self, need_s: float) -> None:
        """Buffer too long: commit the oldest words and cut at a segment end."""
        upto = next((w.seg_end for w in self._words if w.seg_end >= need_s), None)
        cut = need_s if upto is None else upto
        n = sum(1 for w in self._words if w.seg_end <= cut)
        if n > self._done:
            self._queued.append({"final": _join(self._words[self._done:n])})
            self._done = n
        self._trim(cut)
        self._emit_partial(self._queued)

    def _trim(self, cut_s: float) -> None:
        self._audio = self._audio[int(round(cut_s * SAMPLE_RATE)):]
        drop = 0
        while drop < len(self._words) and self._words[drop].seg_end <= cut_s:
            drop += 1
        self._words = [_Word(w.text, w.seg, w.seg_end - cut_s) for w in self._words[drop:]]
        self._done = max(0, self._done - drop)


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
                    pass_task = asyncio.create_task(passes())
                if obj.get("end") is True:
                    break
            elif msg.get("bytes") is not None:
                if state is None:
                    state = StreamState(preferred, fallback, None)
                    pass_task = asyncio.create_task(passes())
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
        scheduler.forget_stream(sid)
