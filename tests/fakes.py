"""A scriptable Engine for tests: no model, deterministic, records calls."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from transcribe.engine import Guess, Result, Segment, Word


@dataclass
class DecodeCall:
    audio: np.ndarray
    language: str
    prompt: str | None
    word_timestamps: bool = False


class FakeEngine:
    """script: dict keyed by audio length (samples) -> text or Result, or a
    callable (audio, language, prompt) -> text or Result. language is what
    detect returns ("" means no speech). A Result is returned as scripted (it
    may carry word timings); plain text asked for with word_timestamps gets
    its words spread evenly over the audio."""

    def __init__(self, script=None, language: str = "en"):
        self.script = script if script is not None else {}
        self.language = language
        self.probability = 1.0
        self.speech_s: float | None = None  # None: all of the audio
        self.pause_s = 0.0
        self.detect_calls: list[np.ndarray] = []
        self.decode_calls: list[DecodeCall] = []
        self.raise_on: Exception | None = None
        self.block_on: threading.Event | None = None
        self.entered = threading.Event()

    def _gate(self):
        self.entered.set()
        if self.block_on is not None:
            self.block_on.wait()
        if self.raise_on is not None:
            raise self.raise_on

    def detect(self, audio: np.ndarray) -> str:
        return self.guess(audio).language

    def guess(self, audio: np.ndarray) -> Guess:
        self.detect_calls.append(audio)
        self._gate()
        speech_s = len(audio) / 16000 if self.speech_s is None else self.speech_s
        return Guess(self.language, self.probability, speech_s, self.pause_s)

    def decode(self, audio: np.ndarray, language: str, prompt: str | None, *,
               word_timestamps: bool = False) -> Result:
        self.decode_calls.append(DecodeCall(audio, language, prompt, word_timestamps))
        self._gate()
        if callable(self.script):
            out = self.script(audio, language, prompt)
        else:
            out = self.script.get(len(audio), "")
        duration = len(audio) / 16000
        if isinstance(out, Result):
            return out
        segments = []
        if out:
            words = []
            if word_timestamps:
                parts = out.split()
                step = duration / len(parts)
                words = [Word(i * step, (i + 1) * step, f" {w}", 0.9)
                         for i, w in enumerate(parts)]
            segments.append(Segment(1, 0.0, duration, out, -0.1, 0.0, 1.0, 0.0, [], words))
        return Result(out, language, duration, segments)
