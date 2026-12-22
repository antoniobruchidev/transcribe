"""`transcribe serve`: TLS rule, background model load, token-safe logging."""
from __future__ import annotations

import copy
import ipaddress
import logging
import os
import re
import threading
from typing import Callable

import uvicorn

from transcribe.app import EngineHolder, create_app
from transcribe.config import Settings, config_dir, valid_clip_timeout
from transcribe.tokens import TokenStore

log = logging.getLogger("transcribe.serve")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_bind(settings: Settings) -> None:
    if bool(settings.tls_cert) != bool(settings.tls_key):
        raise SystemExit("set both tls_cert and tls_key, or neither")
    if _is_loopback(settings.host) or (settings.tls_cert and settings.tls_key):
        return
    raise SystemExit(f"refusing to listen on {settings.host} without TLS: set tls_cert and tls_key")


def check_clip_timeout(settings: Settings) -> None:
    if not valid_clip_timeout(settings.clip_timeout_s):
        raise SystemExit("clip_timeout_s must be a positive number of seconds, "
                         f"not {settings.clip_timeout_s!r}: fix config.json or re-run "
                         "`transcribe setup`")


_QUERY = re.compile(r"(?<=\S)\?[^\s\"']*")


class _StripQuery(logging.Filter):
    """uvicorn logs request paths with their query string; the stream token lives there."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and record.args:
            record.args = tuple(_QUERY.sub("", a) if isinstance(a, str) else a
                                for a in record.args)
        elif not record.args and isinstance(record.msg, str):
            record.msg = _QUERY.sub("", record.msg)
        return True


def log_config() -> dict:
    """uvicorn's logging config, plus the app's own ``transcribe.*`` loggers at
    INFO. The query filter sits on every handler, so it covers each record a
    handler writes, whichever logger (or child logger) it came from."""
    cfg = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    cfg["filters"] = {"strip_query": {"()": _StripQuery}}
    for handler in cfg["handlers"].values():
        handler["filters"] = ["strip_query"]
    cfg["loggers"]["transcribe"] = {"handlers": ["default"], "level": "INFO"}
    return cfg


def build_config(settings: Settings, app) -> uvicorn.Config:
    # websockets' sans-I/O implementation: the legacy one is deprecated
    return uvicorn.Config(app, host=settings.host, port=settings.port, access_log=False,
                          ssl_certfile=settings.tls_cert, ssl_keyfile=settings.tls_key,
                          ws="websockets-sansio", log_config=log_config())


def _is_missing_model(e: Exception) -> bool:
    if isinstance(e, FileNotFoundError):  # includes huggingface_hub LocalEntryNotFoundError
        return True
    text = str(e).lower()
    return isinstance(e, (OSError, ValueError)) and ("snapshot" in text or "local cache" in text
                                                    or "locate the file" in text)


def load_error_message(settings: Settings, e: Exception) -> str:
    if _is_missing_model(e):
        return (f"model {settings.model!r} is not downloaded: run `transcribe download`, "
                "then start again")
    detail = " ".join(f"{type(e).__name__}: {e}".split())[:200]
    return (f"model {settings.model!r} failed to load on {settings.device}/{settings.compute_type} "
            f"({detail}); check the server log, or re-run `transcribe setup`")


def start_loading(settings: Settings, holder: EngineHolder, engine_factory: Callable,
                  *, on_failure: Callable[[], None]) -> threading.Thread:
    def load() -> None:
        try:
            holder.engine = engine_factory(settings.model, settings.device, settings.compute_type)
        except Exception as e:
            holder.error = load_error_message(settings, e)
            log.exception(holder.error)
            on_failure()

    t = threading.Thread(target=load, name="model-load", daemon=True)
    t.start()
    return t


def serve(settings: Settings, *, engine_factory: Callable | None = None) -> None:
    check_bind(settings)
    check_clip_timeout(settings)
    os.environ["HF_HUB_OFFLINE"] = "1"
    if engine_factory is None:
        from transcribe.engine import FasterWhisperEngine as engine_factory
    holder = EngineHolder()
    app = create_app(settings, TokenStore(config_dir() / "tokens.json"), holder)
    config = build_config(settings, app)

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if not self.should_exit:
                start_loading(settings, holder, engine_factory, on_failure=self._fail)

        def _fail(self) -> None:
            self.failed = True
            self.should_exit = True

    server = Server(config)
    server.failed = False
    server.run()
    if server.failed:
        raise SystemExit(1)
