"""Behaviour that only shows under a real uvicorn server (TestClient hides it):
the websocket implementation, and a client hanging up while its clip waits."""
import contextlib
import json
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
from websockets.exceptions import ConnectionClosedOK
from websockets.sync.client import connect

import transcribe.app as appmod
from fakes import FakeEngine
from transcribe.app import EngineHolder, create_app
from transcribe.config import Settings
from transcribe.serve import build_config
from transcribe.tokens import TokenStore


def until(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


@contextlib.contextmanager
def running(app):
    config = build_config(Settings(host="127.0.0.1", port=0), app)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    until(lambda: server.started)
    try:
        yield server.servers[0].sockets[0].getsockname()[1]
    finally:
        server.should_exit = True
        thread.join(10)


@pytest.fixture
def env(config_home):
    tokens = TokenStore(config_home / "tokens.json")
    token = tokens.add("live")
    engine = FakeEngine({16000: "hi"}, language="en")
    holder = EngineHolder()
    holder.engine = engine
    app = create_app(Settings(), tokens, holder)
    return app, token, engine


def test_uvicorn_has_a_websocket_implementation(env):
    app, *_ = env
    for config in (uvicorn.Config(app), build_config(Settings(), app)):
        config.load()
        assert config.ws_protocol_class is not None


def test_stream_handshake_under_uvicorn(env):
    app, token, _ = env
    with running(app) as port:
        with connect(f"ws://127.0.0.1:{port}/v1/stream?token={token}") as ws:
            ws.send(json.dumps({"end": True}))
            frames = []
            with pytest.raises(ConnectionClosedOK):
                while True:
                    frames.append(json.loads(ws.recv(timeout=5)))
    assert frames == [{"done": True}]


def _post(port, token) -> socket.socket:
    body = (b'--B\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
            b"AUDIO\r\n--B--\r\n")
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\n"
              b"Authorization: Bearer " + token.encode()
              + b"\r\nContent-Type: multipart/form-data; boundary=B\r\n"
              + b"Content-Length: %d\r\n\r\n" % len(body) + body)
    return s


def test_disconnect_while_queued_drops_the_clip(env, monkeypatch):
    app, token, engine = env
    monkeypatch.setattr(appmod, "decode_audio", lambda data: np.zeros(16000, np.float32))
    gate = threading.Event()
    engine.block_on = gate
    with running(app) as port:
        scheduler = app.state.scheduler
        first = _post(port, token)
        until(engine.entered.is_set)  # the worker is busy with the first clip
        second = _post(port, token)
        until(lambda: scheduler._clip_count() == 1)  # the second one waits
        second.close()
        until(lambda: scheduler._clip_count() == 0)  # dropped, not run
        gate.set()
        first.settimeout(5)
        assert first.recv(4096).startswith(b"HTTP/1.1 200")
        first.close()
        time.sleep(0.2)
    assert len(engine.detect_calls) == 1
