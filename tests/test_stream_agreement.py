"""StreamState: LocalAgreement-2 over a rolling buffer, language per sentence."""
import numpy as np

from transcribe.engine import Result, Segment
from transcribe.stream import StreamState
from fakes import FakeEngine

SR = 16000


def pcm(seconds: float, value: int = 1000) -> bytes:
    return np.full(int(seconds * SR), value, dtype="<i2").tobytes()


def result(*segments) -> Result:
    """segments: (text, start, end) tuples, times relative to the buffer."""
    segs = [Segment(i, s, e, t, -0.1, 0.0, 1.0, 0.0, []) for i, (t, s, e) in enumerate(segments)]
    return Result(" ".join(t for t, _, _ in segments), "", 0.0, segs)


def scripted(passes, language="en") -> FakeEngine:
    """One decode result per pass; a plain string is one segment over the audio."""
    it = iter(passes)

    def decode(audio, lang, prompt):
        out = next(it)
        if isinstance(out, str):
            return result((out, 0.0, len(audio) / SR)) if out else result()
        return out

    return FakeEngine(decode, language=language)


def state(**kw) -> StreamState:
    kw.setdefault("preferred", None)
    kw.setdefault("fallback", "en")
    kw.setdefault("forced", None)
    return StreamState(**kw)


def step(s: StreamState, engine, seconds: float = 1.0) -> list[dict]:
    s.feed(pcm(seconds))
    assert s.ready_for_pass()
    return s.run_pass(engine)


def finals(events) -> list[str]:
    return [e["final"] for e in events if "final" in e]


def test_words_confirmed_by_two_passes_become_final():
    engine = scripted(["hello world", "hello world how"])
    s = state()
    assert step(s, engine) == [{"partial": "hello world"}]
    assert step(s, engine) == [{"final": "hello world"}, {"partial": "how"}]


def test_final_never_repeats_or_changes():
    engine = scripted(["Hello world", "hello, world foo", "Hello world foo bar",
                       "Hello world foo bar"])
    s = state()
    events = []
    for _ in range(4):
        events += step(s, engine)
    # Agreement ignores case and punctuation; the final keeps this pass's text.
    assert finals(events) == ["hello, world", "foo", "bar"]
    assert events[-1] == {"partial": ""}


def test_partial_is_unconfirmed_tail():
    engine = scripted(["a b c", "a b x y"])
    s = state()
    step(s, engine)
    assert step(s, engine) == [{"final": "a b"}, {"partial": "x y"}]


def test_ready_for_pass_needs_a_second_of_new_audio():
    s = state()
    s.feed(pcm(0.5))
    assert not s.ready_for_pass()
    s.feed(pcm(0.5))
    assert s.ready_for_pass()
    s.run_pass(scripted([""]))
    assert not s.ready_for_pass()


def test_buffer_trimmed_after_sentence_end():
    engine = scripted([
        result(("Ciao a tutti.", 0.0, 1.5), ("allora", 1.5, 2.0)),
        result(("Ciao a tutti.", 0.0, 1.5), ("allora oggi", 1.5, 2.0)),
        result(("allora oggi parliamo", 0.0, 1.5)),
    ])
    s = state()
    step(s, engine)
    assert step(s, engine) == [{"final": "Ciao a tutti. allora"}, {"partial": "oggi"}]
    # The whole first segment is committed and ends a sentence: cut at 1.5 s.
    assert s.buffer_seconds == 0.5
    assert step(s, engine) == [{"final": "oggi"}, {"partial": "parliamo"}]
    assert len(engine.decode_calls[-1].audio) == int(1.5 * SR)


def test_no_trim_while_the_sentence_segment_is_only_partly_committed():
    engine = scripted([
        result(("Ciao. Allora", 0.0, 2.0)),
        result(("Ciao. Dunque", 0.0, 2.0)),
    ])
    s = state()
    step(s, engine)
    assert step(s, engine)[0] == {"final": "Ciao."}
    assert s.buffer_seconds == 2.0  # "Dunque" shares the segment: nothing is cut


def test_buffer_never_exceeds_30s():
    # Every pass disagrees with the last, so nothing is ever confirmed.
    def decode(audio, lang, prompt):
        n = len(engine.decode_calls)
        secs = int(len(audio) // SR)
        return result(*[(f"p{n}w{i}", float(i), float(i + 1)) for i in range(secs)])

    engine = FakeEngine(decode)
    s = state()
    events = []
    for _ in range(45):
        events += step(s, engine)
        assert s.buffer_seconds <= 30.0
    assert all(len(c.audio) <= 30 * SR for c in engine.decode_calls)
    # The oldest unconfirmed words were committed whole, never split.
    out = finals(events)
    assert out and all(w.startswith("p") and "w" in w for f in out for w in f.split())


def test_oversized_frame_still_fits():
    s = state()
    s.feed(pcm(40))
    assert s.buffer_seconds == 30.0


def test_language_held_within_sentence_and_rechosen_after():
    engine = scripted([
        result(("Ciao a", 0.0, 1.0)),
        result(("Ciao a tutti.", 0.0, 2.0)),
        result(("Ciao a tutti.", 0.0, 2.0), ("Good", 2.0, 3.0)),
        result(("Good morning", 0.0, 2.0)),
    ], language="it")
    s = state(preferred="it")
    step(s, engine)
    engine.language = "en"  # detection would now say English...
    step(s, engine)  # ...but the sentence keeps Italian until committed
    assert [c.language for c in engine.decode_calls] == ["it", "it"]
    assert len(engine.detect_calls) == 1
    assert finals(step(s, engine)) == ["tutti."]  # sentence committed, buffer cut
    step(s, engine)
    assert [c.language for c in engine.decode_calls] == ["it", "it", "it", "en"]
    assert len(engine.detect_calls) == 2


def test_mixed_italian_english_sentences():
    engine = scripted([
        result(("Buongiorno a tutti.", 0.0, 2.0)),
        result(("Buongiorno a tutti.", 0.0, 2.0)),
        result(("Let's start.", 0.0, 1.0)),
        result(("Let's start.", 0.0, 2.0)),
    ], language="it")
    s = state(preferred="it", fallback="en")
    events = step(s, engine) + step(s, engine)
    engine.language = "en"
    events += step(s, engine) + step(s, engine)
    assert finals(events) == ["Buongiorno a tutti.", "Let's start."]
    assert [c.language for c in engine.decode_calls] == ["it", "it", "en", "en"]


def test_unrecognised_language_uses_fallback():
    engine = scripted(["bonjour"], language="fr")
    s = state(preferred="it", fallback="en")
    step(s, engine)
    assert engine.decode_calls[0].language == "en"


def test_forced_language_never_detects():
    engine = scripted([
        result(("Hello.", 0.0, 1.0)),
        result(("Hello.", 0.0, 1.0)),
        result(("again", 0.0, 1.0)),
    ])
    s = state(preferred="it", forced="de")
    for _ in range(3):
        step(s, engine)
    assert engine.detect_calls == []
    assert [c.language for c in engine.decode_calls] == ["de", "de", "de"]


def test_odd_length_frames_reassemble():
    samples = np.arange(-8000, 8000, dtype="<i2")
    data = samples.tobytes()
    s = state()
    pos, size = 0, 1
    while pos < len(data):
        s.feed(data[pos:pos + size])
        pos += size
        size = 3 if size == 1 else 1 if size == 5 else size + 2  # odd sizes
    assert s.ready_for_pass()
    engine = scripted([""])
    s.run_pass(engine)
    np.testing.assert_array_equal(engine.detect_calls[0], samples.astype(np.float32) / 32768)


def test_silence_gives_no_events():
    engine = scripted([], language="")
    s = state()
    assert step(s, engine) == []
    assert step(s, engine) == []
    assert engine.decode_calls == []
    assert s.flush(engine) == []


def test_flush_finalises_the_rest():
    engine = scripted(["one two", "one two three", "one two three four"])
    s = state()
    step(s, engine)
    step(s, engine)
    s.feed(pcm(0.2))
    assert s.flush(engine) == [{"final": "three four"}]
    assert s.buffer_seconds == 0.0


def test_flush_without_new_audio_finalises_the_partial():
    engine = scripted(["one two"])
    s = state()
    step(s, engine)
    assert s.flush(engine) == [{"final": "one two"}]
    assert len(engine.decode_calls) == 1
