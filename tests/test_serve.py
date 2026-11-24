import logging
import os
import threading

import pytest
from starlette.testclient import TestClient

from fakes import FakeEngine
from transcribe import serve as serve_mod
from transcribe.app import EngineHolder, create_app
from transcribe.config import Settings
from transcribe.serve import check_bind, install_log_filter, serve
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
    with pytest.raises(SystemExit):
        check_bind(Settings(host="0.0.0.0", tls_cert="c.pem"))


def test_non_loopback_with_tls_ok():
    check_bind(Settings(host="0.0.0.0", tls_cert="c.pem", tls_key="k.pem"))


def _serve_ephemeral(config_home, factory):
    return serve(Settings(host="127.0.0.1", port=0), engine_factory=factory)


def test_offline_env_set_before_engine(config_home, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen = {}
    holder = {}

    def factory(model, device, compute_type):
        seen["offline"] = os.environ.get("HF_HUB_OFFLINE")
        raise RuntimeError("stop")

    with pytest.raises(SystemExit):
        _serve_ephemeral(config_home, factory)
    assert seen["offline"] == "1"


def test_missing_model_message_names_download(config_home, caplog):
    def factory(model, device, compute_type):
        raise OSError("no such model")

    holders = []
    orig = serve_mod.EngineHolder
    serve_mod.EngineHolder = lambda: holders.append(orig()) or holders[-1]
    try:
        with caplog.at_level(logging.ERROR, logger="transcribe.serve"):
            with pytest.raises(SystemExit) as e:
                _serve_ephemeral(config_home, factory)
    finally:
        serve_mod.EngineHolder = orig
    assert e.value.code == 1
    assert "transcribe download" in holders[0].error
    assert "transcribe download" in caplog.text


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


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(self.format(record))


def test_tokens_never_reach_logs():
    install_log_filter()
    cap = _Capture()
    cap.setFormatter(logging.Formatter("%(message)s"))
    token = "SECRET-token-value"
    loggers = [logging.getLogger("uvicorn.error"), logging.getLogger("uvicorn.access")]
    for lg in loggers:
        lg.addHandler(cap)
        lg.setLevel(logging.INFO)
    try:
        logging.getLogger("uvicorn.error").info(
            '%s - "WebSocket %s" [accepted]', "127.0.0.1:5000", f"/v1/stream?token={token}&x=1")
        logging.getLogger("uvicorn.access").info(
            '%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "GET", f"/v1/stream?token={token}", "1.1", 200)
    finally:
        for lg in loggers:
            lg.removeHandler(cap)
    assert len(cap.lines) == 2
    for line in cap.lines:
        assert token not in line
        assert "/v1/stream" in line and "?" not in line
