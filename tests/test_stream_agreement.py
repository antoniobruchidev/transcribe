"""StreamState: LocalAgreement-2 over a rolling buffer, language per sentence.

Scripted passes give word timings in absolute stream seconds; the fake engine
shifts them to the buffer it is handed, like Whisper's buffer-relative times.
"""
import numpy as np
import pytest

from transcribe.engine import Result, Segment, Word
from transcribe.stream import StreamState
from fakes import FakeEngine

SR = 16000


def pcm(seconds: float, value: int = 1000) -> bytes:
    return np.full(int(seconds * SR), value, dtype="<i2").tobytes()


def say(text: str, start: float = 0.0, step: float = 0.5) -> list[tuple]:
    return [(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())]


def result_of(words: list[tuple], offset: float = 0.0) -> Result:
    """One segment holding every word; (text, start, end) shifted by -offset."""
    if not words:
        return Result("", "", 0.0, [])
    timed = [Word(a - offset, b - offset, f" {t}", 0.9) for t, a, b in words]
    text = " ".join(t for t, _, _ in words)
    seg = Segment(0, timed[0].start, timed[-1].end, text, -0.1, 0.0, 1.0, 0.0, [], timed)
    return Result(text, "", 0.0, [seg])


def scripted(s: StreamState, passes, language="en") -> FakeEngine:
    """One pass per entry: text (spoken from 0 s, 0.5 s per word) or word tuples."""
    it = iter(passes)

    def decode(audio, lang, prompt):
        out = next(it)
        return result_of(say(out) if isinstance(out, str) else out, s.buffer_start)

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


def test_stream_passes_ask_for_word_timestamps():
    s = state()
    engine = scripted(s, ["hi"])
    step(s, engine)
    assert engine.decode_calls[0].word_timestamps is True


def test_words_confirmed_by_two_passes_become_final():
    s = state()
    engine = scripted(s, ["hello world", "hello world how"])
    assert step(s, engine) == [{"partial": "hello world"}]
    assert step(s, engine) == [{"final": "hello world"}, {"partial": "how"}]


def test_final_never_repeats_or_changes():
    s = state()
    engine = scripted(s, ["Hello world", "hello, world foo", "Hello world foo bar",
                          "Hello world foo bar"])
    events = []
    for _ in range(4):
        events += step(s, engine)
    # Agreement ignores case and punctuation; the final keeps this pass's text.
    assert finals(events) == ["hello, world", "foo", "bar"]
    assert events[-1] == {"partial": ""}


def test_partial_is_unconfirmed_tail():
    s = state()
    engine = scripted(s, ["a b c", "a b x y"])
    step(s, engine)
    assert step(s, engine) == [{"final": "a b"}, {"partial": "x y"}]


def test_ready_for_pass_needs_a_second_of_new_audio():
    s = state()
    s.feed(pcm(0.5))
    assert not s.ready_for_pass()
    s.feed(pcm(0.5))
    assert s.ready_for_pass()
    s.run_pass(scripted(s, [""]))
    assert not s.ready_for_pass()


# Reviewer repros: a re-decode that drops a filler or respells a number must
# not shift the committed region (words are anchored by time, not count).
UH = {"uh": (0.0, 0.3), "so": (0.3, 0.6), "we": (0.6, 0.9), "start": (0.9, 1.3),
      "now": (1.3, 1.6), "today": (1.6, 2.0)}


def timed(table, text):
    return [(w, *table[w]) for w in text.split()]


def test_dropped_filler_does_not_lose_a_word():
    s = state()
    engine = scripted(s, [timed(UH, t) for t in [
        "uh so we", "uh so we start", "so we start now", "so we start now today",
        "so we start now today"]])
    events = []
    for _ in range(4):
        events += step(s, engine)
    events += s.flush(engine)
    assert finals(events) == ["uh so we", "start", "now", "today"]


def test_respelled_number_does_not_garble_finals():
    t = {"it": (0.0, 0.3), "costs": (0.3, 0.7), "25": (0.7, 1.2), "twenty": (0.7, 0.95),
         "five": (0.95, 1.2), "euro": (1.2, 1.6), "ok": (1.6, 1.9)}
    s = state()
    engine = scripted(s, [timed(t, x) for x in [
        "it costs 25", "it costs 25 euro", "it costs twenty five euro",
        "it costs twenty five euro ok", "it costs twenty five euro ok"]])
    events = []
    for _ in range(4):
        events += step(s, engine)
    events += s.flush(engine)
    assert finals(events) == ["it costs 25", "euro", "ok"]


def test_buffer_trimmed_after_sentence_end():
    s = state()
    engine = scripted(s, ["Ciao a tutti. allora", "Ciao a tutti. allora oggi",
                          say("allora oggi parliamo", start=1.5)])
    step(s, engine)
    assert step(s, engine) == [{"final": "Ciao a tutti. allora"}, {"partial": "oggi"}]
    # Cut right after "tutti." (ends at 1.5 s); "allora" stays in the buffer.
    assert s.buffer_start == 1.5 and s.buffer_seconds == 0.5
    assert step(s, engine) == [{"final": "oggi"}, {"partial": "parliamo"}]
    assert len(engine.decode_calls[-1].audio) == int(1.5 * SR)


def test_cut_lands_after_the_sentence_word_not_the_segment():
    s = state()
    engine = scripted(s, ["Ciao. Allora", "Ciao. Allora"])
    step(s, engine)
    step(s, engine)
    assert s.buffer_start == 0.5


def test_buffer_never_exceeds_30s():
    # Every pass disagrees with the last, so nothing is ever confirmed.
    def decode(audio, lang, prompt):
        n = len(engine.decode_calls)
        words = [Word(float(i), float(i + 1), f" p{n}w{i}", 0.9)
                 for i in range(int(len(audio) // SR))]
        seg = Segment(0, 0.0, len(audio) / SR, "", -0.1, 0.0, 1.0, 0.0, [], words)
        return Result("", "", 0.0, [seg])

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


def test_overflow_commit_rechooses_language():
    s = state(preferred="it", max_buffer_s=3.0)
    engine = scripted(s, ["uno due tre", "quattro cinque sei", "seven eight"], language="it")
    step(s, engine, 2.0)
    step(s, engine, 1.0)
    engine.language = "en"
    s.feed(pcm(1.0))  # 4 s > 3 s: the oldest words are committed, language dropped
    step(s, engine, 0.0)
    assert [c.language for c in engine.decode_calls] == ["it", "it", "en"]
    assert len(engine.detect_calls) == 2


def test_oversized_frame_still_fits():
    s = state()
    s.feed(pcm(40))
    assert s.buffer_seconds == 30.0


def test_language_held_within_sentence_and_rechosen_after():
    s = state(preferred="it")
    engine = scripted(s, ["Ciao a", "Ciao a tutti.", "Ciao a tutti. Good",
                          say("Good morning", start=1.5)], language="it")
    step(s, engine)
    engine.language = "en"  # detection would now say English...
    step(s, engine)  # ...but the sentence keeps Italian until committed
    assert [c.language for c in engine.decode_calls] == ["it", "it"]
    assert len(engine.detect_calls) == 1
    assert finals(step(s, engine)) == ["tutti."]  # sentence committed
    step(s, engine)
    assert [c.language for c in engine.decode_calls] == ["it", "it", "it", "en"]
    assert len(engine.detect_calls) == 2


def test_mixed_italian_english_sentences():
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["Buongiorno a tutti.", "Buongiorno a tutti.",
                          say("Let's start.", start=1.5), say("Let's start.", start=1.5)],
                      language="it")
    events = step(s, engine) + step(s, engine)
    engine.language = "en"
    events += step(s, engine) + step(s, engine)
    assert finals(events) == ["Buongiorno a tutti.", "Let's start."]
    assert [c.language for c in engine.decode_calls] == ["it", "it", "en", "en"]


def test_italian_then_english_inside_one_segment():
    # Whisper often puts both sentences in one segment; the English sentence
    # is still decoded in English once the Italian one is committed.
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["Grazie a tutti.", "Grazie a tutti. Now",
                          "Grazie a tutti. Now let us", say("Now let us begin.", start=1.5)],
                     language="it")
    step(s, engine)
    engine.language = "en"
    assert finals(step(s, engine)) == ["Grazie a tutti."]
    step(s, engine)
    step(s, engine)
    assert [c.language for c in engine.decode_calls] == ["it", "it", "en", "en"]


def hears(engine, language, probability=1.0, speech_s=None):
    engine.language, engine.probability, engine.speech_s = language, probability, speech_s


def languages(engine) -> list[str]:
    return [c.language for c in engine.decode_calls]


@pytest.mark.parametrize("language, probability, speech_s, decoded, settled", [
    ("it", 0.3, 1.0, "it", True),
    ("en", 0.80, 1.0, "en", True),
    ("en", 0.79, 1.0, "it", False),
    ("en", 0.79, 4.9, "it", False),
    ("en", 0.79, 5.0, "en", True),
    ("fr", 1.0, 4.9, "it", False),
    ("fr", 1.0, 5.0, "en", True),
])
def test_the_language_needs_good_evidence(language, probability, speech_s, decoded, settled):
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["uno", "uno due"])
    hears(engine, language, probability, speech_s)
    step(s, engine)
    step(s, engine)
    assert languages(engine) == [decoded] * 2
    assert len(engine.detect_calls) == (1 if settled else 2)


def test_only_partials_and_no_cut_while_the_language_is_open():
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["Ciao.", "Ciao. Come", "Ciao. Come va?"])
    hears(engine, "es", 0.8, 2.0)
    events = step(s, engine) + step(s, engine) + step(s, engine)
    assert events == [{"partial": "Ciao."}, {"partial": "Ciao. Come"},
                      {"partial": "Ciao. Come va?"}]
    assert s.buffer_start == 0.0 and s.buffer_seconds == 3.0


def test_settling_on_the_preferred_language_commits_what_was_agreed():
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["ok allora", "ok allora questo"])
    hears(engine, "en", 0.58)
    step(s, engine)
    hears(engine, "it", 0.55)
    assert step(s, engine) == [{"final": "ok allora"}, {"partial": "questo"}]
    assert languages(engine) == ["it", "it"]


def test_settling_on_the_fallback_drops_the_provisional_words():
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["ok", "ok let us", "ok let us go"])
    hears(engine, "en", 0.6)
    step(s, engine)
    hears(engine, "en", 0.9)
    assert finals(step(s, engine)) == []  # "ok" was heard as Italian: not agreed
    assert finals(step(s, engine)) == ["ok let us"]
    assert languages(engine) == ["it", "en", "en"]


@pytest.mark.parametrize("fed", [0.0, 0.2])
@pytest.mark.parametrize("language", ["en", "es"])
def test_a_stream_that_ends_unsure_stays_in_the_preferred_language(language, fed):
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["ok", "okay"])
    hears(engine, language, 0.79, 1.0)
    step(s, engine)
    s.feed(pcm(fed))
    assert s.flush(engine) == [{"final": "okay"}]
    assert languages(engine) == ["it", "it"]


@pytest.mark.parametrize("language", ["en", "es"])
def test_a_pause_settles_a_short_unclear_utterance(language):
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["Sì", "Sì", "Sì"])
    hears(engine, language, 0.6, 1.0)
    assert finals(step(s, engine)) == []
    engine.pause_s = 1.9
    assert finals(step(s, engine)) == []
    engine.pause_s = 2.0
    assert finals(step(s, engine)) == ["Sì"]
    assert languages(engine) == ["it"] * 3


def test_an_overflow_while_the_language_is_open_commits_the_oldest_words():
    s = state(preferred="it", fallback="en", max_buffer_s=3.0)
    engine = scripted(s, ["uno due tre quattro", "quattro cinque"])
    hears(engine, "es", 0.6, 1.0)
    step(s, engine, 3.0)
    events = step(s, engine, 1.0)
    assert finals(events) == ["uno due"]
    assert languages(engine) == ["it", "it"] and len(engine.detect_calls) == 2


def test_a_new_section_does_not_inherit_the_open_state():
    # settled, committed, and then unsure again: the preferred language, open
    s = state(preferred="it", fallback="en")
    engine = scripted(s, ["Let us go.", "Let us go.", say("bene", start=2.0),
                          say("bene", start=2.0)])
    hears(engine, "en", 0.95)
    assert finals(step(s, engine, 2.0) + step(s, engine)) == ["Let us go."]
    hears(engine, "pt", 0.7, 1.0)
    assert finals(step(s, engine) + step(s, engine)) == []
    assert languages(engine) == ["en", "en", "it", "it"]


@pytest.mark.parametrize("preferred, decoded", [(None, "fr"), ("en", "en")])
def test_an_unsure_guess_settles_at_once_when_there_is_nothing_to_weigh(preferred, decoded):
    s = state(preferred=preferred, fallback="en")
    engine = scripted(s, ["bonjour", "bonjour"])
    hears(engine, "fr", 0.2, 0.5)
    assert finals(step(s, engine) + step(s, engine)) == ["bonjour"]
    assert languages(engine) == [decoded] * 2 and len(engine.detect_calls) == 1


def test_forced_language_never_detects():
    s = state(preferred="it", forced="de")
    engine = scripted(s, ["Hello.", "Hello.", "again"])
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
    engine = scripted(s, [""])
    s.run_pass(engine)
    np.testing.assert_array_equal(engine.detect_calls[0], samples.astype(np.float32) / 32768)


def test_silence_gives_no_events():
    s = state()
    engine = scripted(s, [], language="")
    assert step(s, engine) == []
    assert step(s, engine) == []
    assert engine.decode_calls == []
    assert s.flush(engine) == []


def test_flush_finalises_the_rest():
    s = state()
    engine = scripted(s, ["one two", "one two three", "one two three four"])
    step(s, engine)
    step(s, engine)
    s.feed(pcm(0.2))
    assert s.flush(engine) == [{"final": "three four"}]
    assert s.buffer_seconds == 0.0


def test_flush_without_new_audio_finalises_the_partial():
    s = state()
    engine = scripted(s, ["one two"])
    step(s, engine)
    assert s.flush(engine) == [{"final": "one two"}]
    assert len(engine.decode_calls) == 1


# -- the committed edge (final review C2, I1, I6) -----------------------------

class Speech:
    """A fake Whisper that hears scripted words (text, start, end) in absolute
    stream time, the way large-v3 did in the review's replay:

    - it hears a word only once all of it is in the buffer;
    - it reports a sentence-final word's end ``early`` seconds before its
      audio really ends;
    - a word whose onset was cut away but whose tail (over ``tail`` s) is
      still in the buffer is heard again as the whole word, mid-sentence,
      stretched from the buffer's start.
    """

    def __init__(self, s: StreamState, words, early=0.12, tail=0.05):
        self.s, self.words, self.early, self.tail = s, words, early, tail

    def __call__(self, audio, language, prompt):
        off = self.s.buffer_start
        end = off + len(audio) / SR
        heard = []
        for text, a, b in self.words:
            if b > end or b - max(a, off) <= self.tail:
                continue
            if a < off:  # only the tail is left
                heard.append((text.rstrip(".?!") + ",", off, b + 0.25))
            else:
                final = text.endswith((".", "?", "!"))
                heard.append((text, a, b - self.early if final else b))
        return result_of(heard, off)


def run_speech(words, seconds: int):
    s = state()
    engine = FakeEngine(Speech(s, words))
    events = []
    for _ in range(seconds):
        events += step(s, engine)
    s.feed(pcm(0.5))  # the client's trailing silence, then end
    events += s.flush(engine)
    return finals(events)


def test_sentence_end_is_not_heard_again_after_the_cut():
    # "left." really ends at 0.98 s but is reported ending at 0.86 s; a cut
    # there left its tail to be heard as "left," at the next window's start.
    words = [("Front,", 0.2, 0.6), ("left.", 0.6, 0.98),
             ("Front,", 1.5, 1.9), ("right.", 1.9, 2.3)]
    assert " ".join(run_speech(words, 5)) == "Front, left. Front, right."


def test_flush_does_not_finalise_a_word_tail():
    words = [("Ciao", 0.2, 0.6), ("a", 0.6, 0.7), ("tutti.", 0.7, 1.4)]
    assert " ".join(run_speech(words, 3)) == "Ciao a tutti."


def test_cut_is_padded_short_of_the_next_word():
    s = state()
    engine = scripted(s, [[("Ciao.", 0.0, 0.5), ("Allora", 1.5, 1.9)]] * 2)
    step(s, engine)
    step(s, engine)
    assert s.buffer_start == 0.8  # 0.3 s past the reported end
    s = state()
    engine = scripted(s, [[("Ciao.", 0.0, 0.5), ("Allora", 0.7, 0.9)]] * 2)
    step(s, engine)
    step(s, engine)
    assert round(s.buffer_start, 3) == 0.65  # 0.05 s before the next word


def test_cut_at_the_next_word_when_the_sentence_end_is_stretched():
    s = state()
    engine = scripted(s, [[("Ciao.", 0.0, 0.6), ("Allora", 0.5, 0.9)]] * 2)
    step(s, engine)
    step(s, engine)
    assert s.buffer_start == 0.5


def test_short_word_after_a_stretched_word_is_kept():
    passes = [
        [("compro", 0.0, 0.4), ("pane", 0.4, 1.0)],  # "pane" stretched over "e"
        [("compro", 0.0, 0.4), ("pane", 0.4, 1.0)],
        [("compro", 0.0, 0.4), ("pane", 0.4, 0.85), ("e", 0.85, 0.95), ("vino", 1.1, 1.6)],
        [("compro", 0.0, 0.4), ("pane", 0.4, 0.85), ("e", 0.85, 0.95), ("vino", 1.1, 1.6)],
    ]
    s = state()
    engine = scripted(s, passes)
    events = []
    for _ in passes:
        events += step(s, engine)
    assert finals(events) == ["compro pane", "e vino"]


def test_real_repetition_survives_timestamp_jitter():
    passes = [
        [("no", 0.0, 0.3)],
        [("no", 0.0, 0.3), ("no", 0.3, 0.6)],
        [("no", 0.0, 0.28), ("no", 0.27, 0.6), ("grazie", 0.6, 1.1)],  # jitter
        [("no", 0.0, 0.28), ("no", 0.27, 0.6), ("grazie", 0.6, 1.1)],
    ]
    s = state()
    engine = scripted(s, passes)
    events = []
    for _ in passes:
        events += step(s, engine)
    assert finals(events) == ["no", "no", "grazie"]


def test_respelled_and_retimed_number_is_not_repeated():
    t = {"it": (0.0, 0.3), "costs": (0.3, 0.7), "25": (0.7, 1.2), "twenty": (0.7, 0.95),
         "five": (0.95, 1.35), "euro": (1.35, 1.7), "ok": (1.7, 2.0)}
    s = state()
    engine = scripted(s, [timed(t, x) for x in [
        "it costs 25", "it costs 25 euro", "it costs twenty five euro",
        "it costs twenty five euro ok", "it costs twenty five euro ok"]])
    events = []
    for _ in range(4):
        events += step(s, engine)
    events += s.flush(engine)
    assert finals(events) == ["it costs 25", "euro", "ok"]


# Re-review probes: short words re-timed by real-model jitter (start moves of
# 0.00-0.06 s measured on large-v3) must not release committed words again.

def run_passes(passes, flush=False):
    s = state()
    engine = scripted(s, passes + [passes[-1]])
    events = []
    for _ in passes:
        events += step(s, engine)
    if flush:
        events += s.flush(engine)
    return finals(events)


def test_short_word_retimed_later_does_not_repeat_the_run():
    base = [("compro", 0.0, 0.4), ("pane", 0.4, 0.8), ("e", 0.8, 0.88), ("vino", 0.9, 1.4)]
    later = [("compro", 0.0, 0.4), ("pane", 0.4, 0.83), ("e", 0.85, 0.93),
             ("vino", 0.95, 1.4), ("rosso", 1.5, 1.9)]
    assert run_passes([base, base, later, later], flush=True) == ["compro pane e vino", "rosso"]


def test_whole_run_retimed_earlier_does_not_repeat():
    base = [("ciao", 0.3, 0.6), ("a", 0.6, 0.7), ("tutti", 0.7, 1.1)]
    earlier = [(t, a - 0.1, b - 0.1) for t, a, b in base] + [("bene", 1.4, 1.8)]
    assert run_passes([base, base, earlier, earlier]) == ["ciao a tutti", "bene"]


@pytest.mark.parametrize("shift", [-0.06, 0.10])
def test_run_with_short_words_shifted_does_not_repeat(shift):
    # +0.10 s is the boundary case: MARGIN (0.12 s, strict) clears it with room
    # for float error, and is still shorter than any word a speaker repeats.
    base = [("so", 0.3, 0.5), ("a", 0.5, 0.6), ("che", 0.6, 0.75), ("ora", 0.75, 1.1)]
    moved = [(t, a + shift, b + shift) for t, a, b in base] + [("vieni", 1.3, 1.7)]
    assert run_passes([base, base, moved, moved]) == ["so a che ora", "vieni"]


@pytest.mark.parametrize("length, shift", [(0.06, -0.04), (0.10, -0.06)])
def test_tiny_word_shifted_earlier_does_not_repeat(length, shift):
    base = [("pane", 0.0, 0.5), ("e", 0.5, 0.5 + length), ("vino", 0.5 + length, 1.0)]
    moved = [("pane", 0.0, 0.5 + shift), ("e", 0.5 + shift, 0.5 + length + shift),
             ("vino", 0.5 + length, 1.0), ("rosso", 1.1, 1.5)]
    assert run_passes([base, base, moved, moved]) == ["pane e vino", "rosso"]


def test_long_word_after_a_widely_stretched_word_is_kept():
    stretched = [("compro", 0.0, 0.4), ("pane", 0.4, 1.2)]  # covers "e vino"
    heard = [("compro", 0.0, 0.4), ("pane", 0.4, 0.7), ("e", 0.72, 0.8), ("vino", 0.85, 1.4)]
    assert run_passes([stretched, stretched, heard, heard]) == ["compro pane", "e vino"]


def test_backstop_when_the_pad_is_too_short_for_the_tail():
    # Reported 0.45 s early: past the 0.3 s pad, so the tail is still in the
    # buffer; it is heard again as "left," and must not become a final.
    words = [("Front,", 0.2, 0.6), ("left.", 0.6, 1.4),
             ("Front,", 2.2, 2.6), ("right.", 2.6, 3.0)]
    s = state()
    engine = FakeEngine(Speech(s, words, early=0.45))
    events = []
    for _ in range(5):
        events += step(s, engine)
    s.feed(pcm(0.5))
    events += s.flush(engine)
    assert " ".join(finals(events)) == "Front, left. Front, right."


def test_real_repetition_across_a_sentence_end_survives():
    # "No." is committed (and cut after) while the second "No," is still
    # unconfirmed; that next word shares its text, so no tail guard is set.
    passes = [[("No.", 0.0, 0.3)],
              [("No.", 0.0, 0.3), ("No,", 0.5, 0.8)],
              [("No,", 0.5, 0.8), ("grazie.", 0.8, 1.3)]]
    assert " ".join(run_passes(passes, flush=True)) == "No. No, grazie."
