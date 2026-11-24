"""A scriptable Engine for tests: no model, deterministic, records calls."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from transcribe.engine import Result, Segment


@dataclass
class DecodeCall:
    audio: np.ndarray
    language: str
    prompt: str | None


class FakeEngine:
    """script: dict keyed by audio length (samples) -> text or Result, or a
    callable (audio, language, prompt) -> text or Result. language is what
    detect returns ("" means no speech)."""

    def __init__(self, script=None, language: str = "en"):
        self.script = script if script is not None else {}
        self.language = language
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
        self.detect_calls.append(audio)
        self._gate()
        return self.language

    def decode(self, audio: np.ndarray, language: str, prompt: str | None) -> Result:
        self.decode_calls.append(DecodeCall(audio, language, prompt))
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
            segments.append(Segment(1, 0.0, duration, out, -0.1, 0.0, 1.0, 0.0, []))
        return Result(out, language, duration, segments)
