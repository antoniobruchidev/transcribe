"""The language rule: the preferred language, else the fallback."""
from __future__ import annotations

import numpy as np

from transcribe.engine import Engine, Result


def choose(detected: str, preferred: str | None, fallback: str) -> str:
    if preferred is None:
        return detected or fallback
    return preferred if detected == preferred else fallback


def transcribe_clip(
    engine: Engine,
    audio: np.ndarray,
    *,
    forced: str | None,
    preferred: str | None,
    fallback: str,
    prompt: str | None = None,
) -> Result:
    language = forced or choose(engine.detect(audio), preferred, fallback)
    return engine.decode(audio, language, prompt)
