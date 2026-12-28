import numpy as np
import pytest

from transcribe.engine import FasterWhisperEngine, Guess


class StubModel:
    def __init__(self):
        self.detect_calls = 0

    def detect_language(self, *args, **kwargs):
        self.detect_calls += 1
        return "xx", 0.7, []


def test_detect_silence_is_empty_without_asking_the_model():
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine._model = StubModel()
    assert engine.detect(np.zeros(16000, np.float32)) == ""
    assert engine._model.detect_calls == 0


def test_guess_on_silence():
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine._model = StubModel()
    assert engine.guess(np.zeros(16000, np.float32)) == Guess("", 0.0, 0.0, 0.0)


@pytest.mark.parametrize("spoken, total, speech_s, pause_s", [
    ([(6.0, 7.0)], 7.0, 1.0, 0.0),  # a pause first
    ([(0.0, 0.5), (2.0, 2.5), (4.0, 4.5)], 4.5, 1.5, 0.0),  # pauses between words
    ([(0.0, 1.0)], 4.0, 1.0, 3.0),  # silence at the end
])
def test_guess_counts_only_speech(monkeypatch, spoken, total, speech_s, pause_s):
    # the real voice detector logic, with scripted probabilities for its model
    def model(audio, *args, **kwargs):
        at = np.arange(-(-np.size(audio) // 512)) * 512 / 16000
        return np.array([0.9 if any(a <= t < b for a, b in spoken) else 0.01 for t in at])

    monkeypatch.setattr("faster_whisper.vad.get_vad_model", lambda: model)
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine._model = StubModel()
    guess = engine.guess(np.zeros(int(total * 16000), np.float32))
    assert (guess.language, guess.probability) == ("xx", 0.7)
    assert guess.speech_s == pytest.approx(speech_s, abs=0.15)
    assert guess.pause_s == pytest.approx(pause_s, abs=0.1)


class _W:
    def __init__(self, start, end, word, probability):
        self.start, self.end, self.word, self.probability = start, end, word, probability


class _S:
    def __init__(self, words):
        self.id, self.start, self.end, self.text = 1, 0.0, 1.0, " hi there"
        self.avg_logprob, self.no_speech_prob, self.compression_ratio = -0.1, 0.0, 1.0
        self.temperature, self.tokens, self.words = 0.0, [1, 2], words


class _Info:
    duration = 1.0


class TranscribeStub:
    def __init__(self):
        self.kwargs = []

    def transcribe(self, audio, **kwargs):
        self.kwargs.append(kwargs)
        words = [_W(0.0, 0.4, " hi", 0.9), _W(0.4, 1.0, " there", 0.8)]
        return iter([_S(words if kwargs["word_timestamps"] else None)]), _Info()


def test_decode_passes_word_timestamps_through():
    engine = FasterWhisperEngine.__new__(FasterWhisperEngine)
    engine._model = TranscribeStub()
    plain = engine.decode(np.zeros(16000, np.float32), "en", None)
    assert plain.segments[0].words == []
    assert engine._model.kwargs[0]["word_timestamps"] is False
    assert engine._model.kwargs[0]["vad_filter"] is True
    timed = engine.decode(np.zeros(16000, np.float32), "en", None, word_timestamps=True)
    assert engine._model.kwargs[1]["word_timestamps"] is True
    assert [(w.start, w.end, w.text) for w in timed.segments[0].words] == [
        (0.0, 0.4, " hi"), (0.4, 1.0, " there")]
