import io
import logging
import os
import threading

import pytest
from starlette.testclient import TestClient

from fakes import FakeEngine
from transcribe import serve as serve_mod
from transcribe.app import EngineHolder, create_app
from transcribe.config import Settings
from transcribe.serve import build_config, check_bind, serve
from transcribe.tokens import TokenStore


def test_loopback_without_tls_ok():
    for host in ("127.0.0.1", "localhost", "::1", "127.0.0.5"):
        check_bind(Settings(host=host))


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20"])
def test_all_interfaces_without_tls_refused(host):
    with pytest.raises(SystemExit) as e:
        check_bind(Settings(host=host))
    assert str(e.value) == f"refusing to listen on {host} without TLS: set tls_cert and tls_key"


def test_cert_without_key_refused():
    for host in ("0.0.0.0", "127.0.0.1"):
        with pytest.raises(SystemExit):
            check_bind(Settings(host=host, tls_cert="c.pem"))


def test_non_loopback_with_tls_ok():
    check_bind(Settings(host="0.0.0.0", tls_cert="c.pem", tls_key="k.pem"))


def _serve_ephemeral(config_home, factory):
    return serve(Settings(host="127.0.0.1", port=0), engine_factory=factory)


def test_offline_env_set_before_engine(config_home, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = {}

    def factory(model, device, compute_type):
        seen["offline"] = os.environ.get("HF_HUB_OFFLINE")
        raise RuntimeError("stop")

    with pytest.raises(SystemExit):
        _serve_ephemeral(config_home, factory)
    assert seen["offline"] == "1"


def _fail_with(config_home, caplog, monkeypatch, exc):
    holders = []
    orig = serve_mod.EngineHolder
    monkeypatch.setattr(serve_mod, "EngineHolder", lambda: holders.append(orig()) or holders[-1])

    def factory(model, device, compute_type):
        raise exc

    with caplog.at_level(logging.ERROR, logger="transcribe.serve"):
        with pytest.raises(SystemExit) as e:
            _serve_ephemeral(config_home, factory)
    assert e.value.code == 1
    return holders[0].error


def test_missing_model_message_names_download(config_home, caplog, monkeypatch):
    err = _fail_with(config_home, caplog, monkeypatch, FileNotFoundError("no snapshot"))
    assert "not downloaded" in err and "transcribe download" in err
    assert "transcribe download" in caplog.text


def test_other_load_failure_shows_cause_and_traceback(config_home, caplog, monkeypatch):
    err = _fail_with(config_home, caplog, monkeypatch, RuntimeError("CUDA driver mismatch\nline2"))
    assert "transcribe download" not in err
    assert "failed to load on cpu/int8" in err and "RuntimeError: CUDA driver mismatch line2" in err
    assert "transcribe setup" in err
    assert "Traceback" in caplog.text and "CUDA driver mismatch" in caplog.text


def test_long_error_truncated():
    msg = serve_mod.load_error_message(Settings(), RuntimeError("x" * 1000))
    assert len(msg) < 400


def test_healthz_loaded_false_while_loading(config_home):
    gate = threading.Event()
    holder = EngineHolder()
    app = create_app(Settings(), TokenStore(config_home / "tokens.json"), holder)
    t = serve_mod.start_loading(Settings(), holder, lambda m, d, c: (gate.wait(5), FakeEngine())[1],
                                on_failure=lambda: None)
    with TestClient(app) as c:
        assert c.get("/healthz").json()["loaded"] is False
        gate.set()
        t.join(5)
        assert c.get("/healthz").json()["loaded"] is True


@pytest.fixture
def served_logs(config_home):
    """Logging as `serve` configures it, with every handler writing to one buffer."""
    tokens = TokenStore(config_home / "tokens.json")
    holder = EngineHolder()
    holder.engine = FakeEngine()
    app = create_app(Settings(), tokens, holder)
    build_config(Settings(), app)
    handlers = {h for name in ("transcribe", "uvicorn")
                for h in logging.getLogger(name).handlers}
    buf = io.StringIO()
    old = [(h, h.setStream(buf)) for h in handlers]
    try:
        yield app, tokens, buf
    finally:
        for h, stream in old:
            h.setStream(stream)


def test_app_request_lines_are_logged(served_logs):
    app, tokens, buf = served_logs
    token = tokens.add("logged-app")
    with TestClient(app) as c:
        assert c.get("/v1/models", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert "app=logged-app route=/v1/models" in buf.getvalue()
    assert "INFO" in buf.getvalue()


def test_tokens_never_reach_logs(served_logs):
    *_, buf = served_logs
    token = "SECRET-token-value"
    path = f"/v1/stream?token={token}&x=1"
    logging.getLogger("uvicorn.error").info('%s - "WebSocket %s" [accepted]', "127.0.0.1:5000", path)
    logging.getLogger("transcribe.http").info("route=%s", path)
    # a logger no one configured by name: the handler, not the logger, filters
    logging.getLogger("transcribe.some.child").warning("request line %s", path)
    logging.getLogger("uvicorn.error").warning(f"unformatted {path}")
    lines = buf.getvalue().splitlines()
    assert len(lines) == 4
    for line in lines:
        assert token not in line
        assert "/v1/stream" in line and "?" not in line


@pytest.mark.parametrize("bad", [0, -5, "120", None, True, float("inf"), float("nan")])
def test_unusable_clip_timeout_refused(config_home, bad):
    def factory(model, device, compute_type):
        raise AssertionError("must not get as far as loading")

    with pytest.raises(SystemExit) as e:
        serve(Settings(port=0, clip_timeout_s=bad), engine_factory=factory)
    assert "clip_timeout_s must be a positive number of seconds" in str(e.value)
