import numpy as np

from transcribe.engine import FasterWhisperEngine


class StubModel:
    def __init__(self):
        self.detect_calls = 0

    def detect_language(self, *args, **kwargs):
        self.detect_calls += 1
        return "xx", 1.0, []


def test_detect_silence_is_empty_without_asking_the_model():
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine._model = StubModel()
    assert engine.detect(np.zeros(16000, np.float32)) == ""
    assert engine._model.detect_calls == 0
