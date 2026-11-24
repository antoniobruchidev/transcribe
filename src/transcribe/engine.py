"""The speech-to-text seam: an Engine protocol plus the faster-whisper adapter.

faster-whisper is imported lazily so importing this module never loads it
(serve sets HF_HUB_OFFLINE before the first import).
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


class InvalidAudio(Exception):
    """The bytes could not be decoded as audio."""


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    avg_logprob: float
    no_speech_prob: float
    compression_ratio: float
    temperature: float
    tokens: list[int] = field(default_factory=list)


@dataclass
class Result:
    text: str
    language: str
    duration: float
    segments: list[Segment]


class Engine(Protocol):
    """Audio is float32 mono 16 kHz."""

    def detect(self, audio: np.ndarray) -> str:
        """Language code, or "" when there is no speech."""
        ...

    def decode(self, audio: np.ndarray, language: str, prompt: str | None) -> Result: ...


def decode_audio(data: bytes) -> np.ndarray:
    from faster_whisper import decode_audio as _decode

    try:
        audio = _decode(io.BytesIO(data), sampling_rate=16000)
    except Exception as exc:
        raise InvalidAudio("could not decode audio") from exc
    if audio.size == 0:
        raise InvalidAudio("no audio in input")
    return audio


class FasterWhisperEngine:
    def __init__(self, model: str, device: str, compute_type: str):
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def detect(self, audio: np.ndarray) -> str:
        from faster_whisper.vad import get_speech_timestamps

        # detect_language does not fail on a no-speech clip: it runs the
        # encoder on padding and returns a hallucinated language. Check first.
        if not get_speech_timestamps(audio):
            return ""
        language, _prob, _all = self._model.detect_language(audio, vad_filter=True)
        return language or ""

    def decode(self, audio: np.ndarray, language: str, prompt: str | None) -> Result: ...


def decode_audio(data: bytes) -> np.ndarray:
    from faster_whisper import decode_audio as _decode

    try:
        audio = _decode(io.BytesIO(data), sampling_rate=16000)
    except Exception as exc:
        raise InvalidAudio("could not decode audio") from exc
    if audio.size == 0:
        raise InvalidAudio("no audio in input")
    return audio


class FasterWhisperEngine:
    def __init__(self, model: str, device: str, compute_type: str):
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def detect(self, audio: np.ndarray) -> str:
        try:
            language, _prob, _all = self._model.detect_language(audio, vad_filter=True)
        except ValueError:
            # VAD kept no speech: np.concatenate of zero chunks.
            return ""
        return language or ""

    def decode(self, audio: np.ndarray, language: str, prompt: str | None) -> Result:
        segments, info = self._model.transcribe(
            audio,
            language=language,
            initial_prompt=prompt or None,
            vad_filter=True,
        )
        out = [
            Segment(
                id=s.id,
                start=s.start,
                end=s.end,
                text=s.text,
                avg_logprob=s.avg_logprob,
                no_speech_prob=s.no_speech_prob,
                compression_ratio=s.compression_ratio,
                temperature=s.temperature,
                tokens=list(s.tokens),
            )
            for s in segments
        ]
        text = "".join(s.text for s in out).strip()
        return Result(text, language, info.duration, out)
