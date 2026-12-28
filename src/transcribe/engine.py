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
class Word:
    start: float
    end: float
    text: str
    probability: float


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
    words: list[Word] = field(default_factory=list)  # empty unless word_timestamps


@dataclass
class Result:
    text: str
    language: str
    duration: float
    segments: list[Segment]


@dataclass
class Guess:
    language: str  # "" when there is no speech
    probability: float
    speech_s: float  # seconds of speech it rests on, pauses left out
    pause_s: float  # seconds without speech at the end


class Engine(Protocol):
    """Audio is float32 mono 16 kHz."""

    def detect(self, audio: np.ndarray) -> str:
        """Language code, or "" when there is no speech."""
        ...

    def guess(self, audio: np.ndarray) -> Guess:
        """``detect`` with how sure it is."""
        ...

    def decode(self, audio: np.ndarray, language: str, prompt: str | None, *,
               word_timestamps: bool = False) -> Result: ...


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
        return self.guess(audio).language

    def guess(self, audio: np.ndarray) -> Guess:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        # detect_language does not fail on a no-speech clip: it runs the
        # encoder on padding and returns a hallucinated language. Check first.
        if not get_speech_timestamps(audio):
            return Guess("", 0.0, 0.0, 0.0)
        language, probability, _all = self._model.detect_language(audio, vad_filter=True)
        # the default options join words up to 2 s apart and pad them
        spoken = get_speech_timestamps(
            audio, VadOptions(min_silence_duration_ms=250, speech_pad_ms=0))
        speech = sum(s["end"] - s["start"] for s in spoken)
        pause = len(audio) - spoken[-1]["end"] if spoken else 0
        return Guess(language or "", probability, speech / 16000, max(pause, 0) / 16000)

    def decode(self, audio: np.ndarray, language: str, prompt: str | None, *,
               word_timestamps: bool = False) -> Result:
        segments, info = self._model.transcribe(
            audio,
            language=language,
            initial_prompt=prompt or None,
            vad_filter=True,
            word_timestamps=word_timestamps,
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
                words=[Word(w.start, w.end, w.word, w.probability) for w in s.words or ()],
            )
            for s in segments
        ]
        text = "".join(s.text for s in out).strip()
        return Result(text, language, info.duration, out)
