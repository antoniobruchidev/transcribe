import logging
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import transcribe.app as appmod
from transcribe.app import EngineHolder, create_app
from transcribe.config import Settings
from transcribe.engine import InvalidAudio
from transcribe.tokens import TokenStore
from fakes import FakeEngine

AUDIO = np.zeros(16000, dtype=np.float32)
TEXT = "secret transcript words"


@pytest.fixture(autouse=True)
def fake_decode(monkeypatch):
    def fake(data: bytes):
        if data == b"AUDIO":
            return AUDIO
        raise InvalidAudio("bad")

    monkeypatch.setattr(appmod, "decode_audio", fake)


@pytest.fixture
def env(config_home):
    tokens = TokenStore(config_home / "tokens.json")
    token = tokens.add("tester")
    engine = FakeEngine({16000: TEXT}, language="en")
    holder = EngineHolder()
    holder.engine = engine
    app = create_app(Settings(), tokens, holder)
    with TestClient(app) as client:
        yield client, {"Authorization": f"Bearer {token}"}, engine, holder, app


def post(client, headers, data=b"AUDIO", **fields):
    return client.post("/v1/audio/transcriptions", headers=headers,
                       files={"file": ("a.wav", data)}, data=fields)


def test_healthz_needs_no_token_and_reports_loaded(env):
    client, _, _, holder, _ = env
    assert client.get("/healthz").json() == {
        "ok": True, "model": Settings().model, "loaded": True}
    holder.engine, holder.error = None, "boom"
    body = client.get("/healthz").json()
    assert body["ok"] is False and body["error"] == "boom"


def test_models_needs_token(env):
    client, headers, *_ = env
    assert client.get("/v1/models").status_code == 401
    r = client.get("/v1/models", headers=headers)
    assert r.status_code == 200
    assert r.json()["data"][0] == {
        "id": Settings().model, "object": "model", "owned_by": "transcribe"}


def test_clip_json_text_and_verbose_formats(env):
    client, headers, *_ = env
    assert post(client, headers).json() == {"text": TEXT}
    r = post(client, headers, response_format="text")
    assert r.headers["content-type"].startswith("text/plain") and r.text == TEXT
    v = post(client, headers, response_format="verbose_json").json()
    assert v["task"] == "transcribe" and v["language"] == "en" and v["text"] == TEXT
    assert v["duration"] == 1.0 and v["segments"][0]["text"] == TEXT
    assert post(client, headers, response_format="srt").status_code == 400


def test_language_param_forces_language(env):
    client, headers, engine, *_ = env
    assert post(client, headers, language="it").status_code == 200
    assert engine.decode_calls[-1].language == "it"
    assert engine.detect_calls == []
    r = post(client, headers, language="english")
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"


def test_missing_file_is_400(env):
    client, headers, *_ = env
    r = client.post("/v1/audio/transcriptions", headers=headers, data={"model": "x"},
                    files={"other": ("a", b"x")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request_error"


def test_bad_token_is_401_openai_shape(env):
    client, *_ = env
    r = post(client, {"Authorization": "Bearer nope"})
    assert r.status_code == 401
    assert r.json() == {"error": {"message": "Incorrect API key provided.",
                                  "type": "invalid_request_error",
                                  "code": "invalid_api_key"}}


def test_broken_token_store_is_500_not_crash(env, config_home):
    client, headers, *_ = env
    (config_home / "tokens.json").write_text("{not json")
    r = client.get("/v1/models", headers=headers)
    assert r.status_code == 500 and r.json()["error"]["code"] == "server_error"


def test_too_large_is_413(env, monkeypatch):
    client, headers, *_ = env
    monkeypatch.setattr(appmod, "MAX_CLIP_BYTES", 1000)
    r = post(client, headers, data=b"x" * 5000)  # Content-Length over cap
    assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"

    def chunks():
        yield b"--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a\"\r\n\r\n"
        for _ in range(10):
            yield b"x" * 500
        yield b"\r\n--B--\r\n"

    r = client.post("/v1/audio/transcriptions", content=chunks(), headers={
        **headers, "Content-Type": "multipart/form-data; boundary=B"})
    assert r.status_code == 413


def test_garbage_audio_is_400_and_worker_survives(env):
    client, headers, *_ = env
    r = post(client, headers, data=b"garbage")
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_audio"
    assert post(client, headers).status_code == 200


def test_model_loading_is_503(env):
    client, headers, _, holder, _ = env
    holder.engine = None
    r = post(client, headers)
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_loading"


def test_queue_full_is_503_with_retry_after(env, monkeypatch):
    client, headers, _, _, app = env

    async def full(fn, timeout=120):
        raise appmod.QueueFull()

    monkeypatch.setattr(app.state.scheduler, "submit_clip", full)
    r = post(client, headers)
    assert r.status_code == 503 and r.headers["retry-after"] == "5"
    assert r.json()["error"]["code"] == "queue_full"


def test_clip_timeout_is_504(env, monkeypatch):
    client, headers, _, _, app = env

    async def slow(fn, timeout=120):
        raise appmod.ClipTimeout()

    monkeypatch.setattr(app.state.scheduler, "submit_clip", slow)
    r = post(client, headers)
    assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"


def test_clip_route_gives_up_after_the_configured_time(config_home):
    tokens = TokenStore(config_home / "tokens.json")
    token = tokens.add("tester")
    engine = FakeEngine({16000: TEXT})
    engine.block_on = threading.Event()
    holder = EngineHolder()
    holder.engine = engine
    app = create_app(Settings(clip_timeout_s=0.2), tokens, holder)
    with TestClient(app) as client:
        started = time.monotonic()
        release = threading.Timer(5, engine.block_on.set)  # never hang a failing run
        release.start()
        try:
            r = post(client, {"Authorization": f"Bearer {token}"})
            assert r.status_code == 504 and r.json()["error"]["code"] == "timeout"
            assert time.monotonic() - started < 4
        finally:
            release.cancel()
            engine.block_on.set()


def test_logs_never_contain_text(env, caplog):
    client, headers, *_ = env
    with caplog.at_level(logging.DEBUG):
        assert post(client, headers).status_code == 200
    assert "route=/v1/audio/transcriptions" in caplog.text and "app=tester" in caplog.text
    assert TEXT not in caplog.text


def test_large_clip_never_rolls_to_disk(env, monkeypatch):
    client, headers, *_ = env
    rolled = []
    real = appmod.MultiPartParser.parse

    async def spy(self):
        form = await real(self)
        rolled.append(form["file"].file._rolled)
        return form

    monkeypatch.setattr(appmod.MultiPartParser, "parse", spy)
    r = post(client, headers, data=b"x" * (2 * 1024 * 1024))  # > 1 MB, < cap
    assert r.status_code == 400  # not decodable, but it was parsed
    assert rolled == [False]


def test_clips_never_ask_for_word_timestamps(env):
    client, headers, engine, *_ = env
    v = post(client, headers, response_format="verbose_json").json()
    assert "words" not in v["segments"][0]
    assert engine.decode_calls[-1].word_timestamps is False
