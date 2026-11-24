import numpy as np

from fakes import FakeEngine
from transcribe import languages
from transcribe.languages import choose, transcribe_clip


def audio(n=16000):
    return np.zeros(n, dtype=np.float32)


def test_preferred_detected_stays():
    assert choose("it", "it", "en") == "it"


def test_other_goes_to_fallback():
    assert choose("de", "it", "en") == "en"


def test_english_preferred_has_no_second_language():
    assert choose("fr", "en", "en") == "en"


def test_no_preference_keeps_detected():
    assert choose("de", None, "en") == "de"
    assert choose("", None, "en") == "en"


def test_forced_skips_detect():
    engine = FakeEngine({16000: "ciao"})
    result = transcribe_clip(engine, audio(), forced="it", preferred="en", fallback="en")
    assert engine.detect_calls == []
    assert engine.decode_calls[0].language == "it"
    assert result.text == "ciao"


def test_clip_decoded_once():
    engine = FakeEngine({16000: "hello"}, language="de")
    result = transcribe_clip(
        engine, audio(), forced=None, preferred="it", fallback="en", prompt="p"
    )
    assert len(engine.detect_calls) == 1
    assert len(engine.decode_calls) == 1
    assert engine.decode_calls[0].language == "en"
    assert engine.decode_calls[0].prompt == "p"
    assert result.language == "en"


def test_no_speech_uses_fallback():
    engine = FakeEngine({}, language="")
    transcribe_clip(engine, audio(), forced=None, preferred="it", fallback="en")
    assert engine.decode_calls[0].language == "en"


def test_module_exports():
    assert hasattr(languages, "choose")
