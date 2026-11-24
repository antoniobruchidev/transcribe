"""WS /v1/stream: auth, protocol, limits, idle close, logging."""
import asyncio
import contextlib
import logging
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from transcribe.app import EngineHolder, create_app
from transcribe.config import Settings
from transcribe.tokens import TokenStore
from fakes import FakeEngine

SR = 16000
TEXT = "secret meeting words"


def pcm(seconds: float) -> bytes:
    return np.full(int(seconds * SR), 1000, dtype="<i2").tobytes()


@pytest.fixture
def env(config_home):
    tokens = TokenStore(config_home / "tokens.json")
    token = tokens.add("listener")
    engine = FakeEngine(lambda audio, language, prompt: TEXT, language="en")
    holder = EngineHolder()
    holder.engine = engine
    app = create_app(Settings(), tokens, holder, stream_idle_s=0.3)
    with TestClient(app) as client:
        yield client, token, engine, holder


def connect(client, token, **kw):
    return client.websocket_connect(f"/v1/stream?token={token}", **kw)


def until_closed(ws) -> tuple[list[dict], int]:
    """All JSON frames until the server closes, plus the close code."""
    import json

    out = []
    while True:
        msg = ws.receive()
        if msg["type"] == "websocket.close":
            return out, msg["code"]
        out.append(json.loads(msg["text"]))


def closed_with(ws) -> int:
    with pytest.raises(WebSocketDisconnect) as e:
        ws.receive_json()
    return e.value.code


@pytest.mark.parametrize("query", ["", "?token=wrong"])
def test_stream_bad_token_closes_1008(env, query):
    client, *_ = env
    with client.websocket_connect(f"/v1/stream{query}") as ws:
        assert closed_with(ws) == 1008


def test_stream_header_token_accepted(env):
    client, token, *_ = env
    with client.websocket_connect(
            "/v1/stream", headers={"Authorization": f"Bearer {token}"}) as ws:
        ws.send_json({})
        ws.send_bytes(pcm(1))
        assert ws.receive_json() == {"partial": TEXT}


def test_stream_query_token_accepted(env):
    client, token, *_ = env
    with connect(client, token) as ws:
        ws.send_json({})
        ws.send_bytes(pcm(1))
        assert ws.receive_json() == {"partial": TEXT}


def test_end_flushes_then_done(env):
    client, token, *_ = env
    with connect(client, token) as ws:
        ws.send_bytes(pcm(0.5))  # no config frame: it is optional
        ws.send_bytes(pcm(0.7))
        ws.send_json({"end": True})
        events, code = until_closed(ws)
    assert code == 1000
    assert events[-1] == {"done": True}
    assert [e["final"] for e in events if "final" in e] == [TEXT]


def test_first_frame_language_forces_it(env):
    client, token, engine, _ = env
    with connect(client, token) as ws:
        ws.send_json({"language": "it"})
        ws.send_bytes(pcm(1))
        ws.send_json({"end": True})
        until_closed(ws)
    assert engine.detect_calls == []
    assert {c.language for c in engine.decode_calls} == {"it"}


def test_bad_first_frame_closes_1007(env):
    client, token, *_ = env
    with connect(client, token) as ws:
        ws.send_json({"language": "italian"})
        assert closed_with(ws) == 1007


def test_ninth_stream_refused_1013(env):
    client, token, *_ = env
    with contextlib.ExitStack() as stack:
        for _ in range(8):
            ws = stack.enter_context(connect(client, token))
            ws.send_json({})
        with connect(client, token) as ninth:
            assert closed_with(ninth) == 1013
    with connect(client, token) as ws:  # slots free again once those close
        ws.send_json({})
        ws.send_bytes(pcm(1))
        assert ws.receive_json() == {"partial": TEXT}


def test_stream_refused_1013_while_model_loads(env):
    client, token, _, holder = env
    holder.engine = None
    with connect(client, token) as ws:
        assert closed_with(ws) == 1013


def test_idle_stream_closed(env):
    client, token, *_ = env
    with connect(client, token) as ws:
        ws.send_json({})
        ws.send_bytes(pcm(1))
        events, code = until_closed(ws)  # nothing more is sent: the idle timer fires
    assert code == 1000
    assert [e["final"] for e in events if "final" in e] == [TEXT]


def test_stream_route_log_line_has_neither_token_nor_text(env, caplog):
    """Covers the app's own per-stream log line only. TestClient bypasses
    uvicorn, whose websocket accept line would carry ?token=; the serve task
    filters that line and tests it through a real server."""
    client, token, *_ = env
    with caplog.at_level(logging.DEBUG):
        with connect(client, token) as ws:
            ws.send_json({})
            ws.send_bytes(pcm(1))
            ws.send_json({"end": True})
            until_closed(ws)
    assert token not in caplog.text
    assert TEXT not in caplog.text and "secret" not in caplog.text
    lines = [r.getMessage() for r in caplog.records if "route=/v1/stream" in r.getMessage()]
    assert len(lines) == 1
    assert "app=listener" in lines[0] and "code=1000" in lines[0] and "seconds=" in lines[0]


def test_failed_pass_closes_1011_without_logging_text(env, caplog):
    client, token, engine, _ = env
    engine.raise_on = RuntimeError(TEXT)
    with caplog.at_level(logging.DEBUG):
        with connect(client, token) as ws:
            ws.send_json({})
            ws.send_bytes(pcm(1))
            assert closed_with(ws) == 1011
    assert TEXT not in caplog.text and "code=1011" in caplog.text


def test_client_disconnect_mid_pass_leaves_nothing_running(env, caplog):
    client, token, engine, _ = env
    scheduler = client.app.state.scheduler
    forgotten = []
    real_forget = scheduler.forget_stream
    scheduler.forget_stream = lambda sid: (forgotten.append(sid), real_forget(sid))
    engine.block_on = threading.Event()
    try:
        with caplog.at_level(logging.INFO):
            with connect(client, token) as ws:
                ws.send_json({})
                ws.send_bytes(pcm(1))
                assert engine.entered.wait(2)  # the pass is running in the worker
                ws.close(1001)
                deadline = time.monotonic() + 2
                while "route=/v1/stream" not in caplog.text and time.monotonic() < deadline:
                    time.sleep(0.01)
                assert "code=1001" in caplog.text
                assert len(forgotten) == 1 and scheduler._pass_count() == 0
                names = client.portal.call(
                    lambda: [t.get_name() for t in asyncio.all_tasks()])
                assert not any(n.startswith("stream-pass-") for n in names)
    finally:
        engine.block_on.set()
