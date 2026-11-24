"""HTTP app: health, models, the OpenAI-compatible clip endpoint and live streams."""
from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartParser
from starlette.datastructures import UploadFile
from starlette.websockets import WebSocketDisconnect

from transcribe.config import Settings
from transcribe.engine import Engine, InvalidAudio, decode_audio
from transcribe.languages import transcribe_clip
from transcribe.scheduler import ClipTimeout, QueueFull, Scheduler
from transcribe.stream import serve_stream
from transcribe.tokens import TokenStore

log = logging.getLogger("transcribe.http")

MAX_CLIP_BYTES = 25 * 1024 * 1024
CLIP_TIMEOUT = 120
RESPONSE_FORMATS = {"json", "text", "verbose_json"}
LANGUAGE = re.compile(r"[a-z]{2,3}")


class EngineHolder:
    """Filled in by serve once model loading ends (engine or error)."""

    def __init__(self) -> None:
        self.engine: Engine | None = None
        self.error: str | None = None


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str,
                 type_: str | None = None, headers: dict[str, str] | None = None):
        self.status, self.code, self.message = status, code, message
        self.type = type_ or code
        self.headers = headers


def _error_response(e: ApiError) -> JSONResponse:
    body = {"error": {"message": e.message, "type": e.type, "code": e.code}}
    return JSONResponse(body, status_code=e.status, headers=e.headers)


def _segment_json(segment) -> dict:
    out = asdict(segment)
    out.pop("words")  # clips never ask for word timestamps
    return out


def bearer_token(authorization: str | None) -> str:
    if authorization and authorization[:7].lower() == "bearer ":
        return authorization[7:].strip()
    return ""


def app_name_for(tokens: TokenStore, token: str) -> str | None:
    """Token owner, or None. Raises only if the token store itself is broken."""
    return tokens.check(token) if token else None


async def _disconnect(request: Request) -> None:
    """Returns once the client has gone (the body is already read)."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _unless_disconnected(request: Request, work):
    """Await ``work``; if the client disconnects first, cancel it (a queued
    clip is then dropped before it reaches the model) and answer 499."""
    task = asyncio.ensure_future(work)
    gone = asyncio.ensure_future(_disconnect(request))
    try:
        await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        gone.cancel()
        if not task.done():
            task.cancel()
            await asyncio.wait({task})  # let the scheduler drop the job
    if task.cancelled():
        raise ApiError(499, "client_closed", "The client closed the request.",
                       "invalid_request_error")
    return task.result()


def create_app(settings: Settings, tokens: TokenStore, engine_holder: EngineHolder, *,
               stream_idle_s: float = 60.0, max_streams: int = 8) -> FastAPI:
    scheduler = Scheduler()
    open_streams = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        scheduler.start()
        try:
            yield
        finally:
            await asyncio.to_thread(scheduler.stop)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.scheduler = scheduler
    app.state.tokens = tokens
    app.state.engine_holder = engine_holder

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, e: ApiError):
        return _error_response(e)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, e: StarletteHTTPException):
        return _error_response(ApiError(
            e.status_code, "not_found" if e.status_code == 404 else "http_error",
            str(e.detail), "invalid_request_error"))

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, e: Exception):
        log.error("unhandled error", exc_info=(type(e), e, e.__traceback__))
        return _error_response(ApiError(500, "server_error", "Internal server error."))

    @app.middleware("http")
    async def _log(request: Request, call_next):
        started = time.monotonic()
        request.state.app_name = "-"
        request.state.nbytes = 0
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            log.info("app=%s route=%s bytes=%d seconds=%.3f status=%d",
                     request.state.app_name, request.url.path, request.state.nbytes,
                     time.monotonic() - started, status)

    def authenticate(request: Request) -> str:
        token = bearer_token(request.headers.get("authorization"))
        try:
            name = app_name_for(tokens, token)
        except Exception:
            log.exception("token store failed")
            raise ApiError(500, "server_error", "token store unavailable")
        if name is None:
            raise ApiError(401, "invalid_api_key", "Incorrect API key provided.",
                           "invalid_request_error")
        request.state.app_name = name
        return name

    @app.get("/healthz")
    async def healthz():
        if engine_holder.error:
            return {"ok": False, "model": settings.model, "loaded": False,
                    "error": engine_holder.error}
        return {"ok": True, "model": settings.model, "loaded": engine_holder.engine is not None}

    @app.get("/v1/models")
    async def models(request: Request):
        authenticate(request)
        return {"object": "list", "data": [
            {"id": settings.model, "object": "model", "owned_by": "transcribe"}]}

    async def counted_stream(request: Request):
        limit = MAX_CLIP_BYTES
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise ApiError(413, "file_too_large", "Audio file is too large.",
                           "invalid_request_error")
        async for chunk in request.stream():
            request.state.nbytes += len(chunk)
            if request.state.nbytes > limit:
                raise ApiError(413, "file_too_large", "Audio file is too large.",
                               "invalid_request_error")
            yield chunk

    def bad_request(code: str, message: str) -> ApiError:
        return ApiError(400, code, message, "invalid_request_error")

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(request: Request):
        authenticate(request)
        engine = engine_holder.engine
        if engine is None:
            raise ApiError(503, "model_loading", "The model is still loading.", "server_error")

        ctype = request.headers.get("content-type", "")
        if not ctype.lower().startswith("multipart/form-data"):
            raise bad_request("invalid_request_error", "Expected multipart/form-data.")
        try:
            parser = MultiPartParser(request.headers, counted_stream(request))
            parser.spool_max_size = MAX_CLIP_BYTES + 1  # audio never rolls to disk
            form = await parser.parse()
        except ApiError:
            raise
        except Exception:
            raise bad_request("invalid_request_error", "Malformed multipart body.")

        try:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise bad_request("invalid_request_error", "Missing required field: file.")
            data = await upload.read()

            fmt = form.get("response_format") or "json"
            if not isinstance(fmt, str) or fmt not in RESPONSE_FORMATS:
                raise bad_request("invalid_request_error",
                                  "response_format must be one of: json, text, verbose_json.")
            language = form.get("language") or None
            if language is not None and (not isinstance(language, str)
                                         or not LANGUAGE.fullmatch(language)):
                raise bad_request("invalid_request_error",
                                  "language must be a 2-3 letter language code such as 'en'.")
            prompt = form.get("prompt") or None
            if prompt is not None and not isinstance(prompt, str):
                raise bad_request("invalid_request_error", "prompt must be text.")
        finally:
            await form.close()

        try:
            audio = await asyncio.to_thread(decode_audio, data)
        except InvalidAudio:
            raise bad_request("invalid_audio", "Could not decode the audio file.")

        def job():
            return transcribe_clip(
                engine, audio, forced=language, preferred=settings.preferred_language,
                fallback=settings.fallback_language, prompt=prompt)

        try:
            result = await _unless_disconnected(
                request, scheduler.submit_clip(job, timeout=CLIP_TIMEOUT))
        except QueueFull:
            raise ApiError(503, "queue_full", "Too many clips are waiting; retry shortly.",
                           "server_error", {"Retry-After": "5"})
        except ClipTimeout:
            raise ApiError(504, "timeout", "Transcription timed out.", "server_error")
        except Exception:
            log.exception("transcription failed")
            raise ApiError(500, "server_error", "Transcription failed.")

        if fmt == "text":
            return PlainTextResponse(result.text)
        if fmt == "verbose_json":
            return {"task": "transcribe", "language": result.language,
                    "duration": result.duration, "text": result.text,
                    "segments": [_segment_json(s) for s in result.segments]}
        return {"text": result.text}

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket):
        # One log line per stream; never the query string (it may hold the token).
        nonlocal open_streams
        started, name, code = time.monotonic(), "-", 1011
        await ws.accept()
        try:
            token = (bearer_token(ws.headers.get("authorization"))
                     or ws.query_params.get("token", ""))
            try:
                found = app_name_for(tokens, token)
            except Exception:
                log.error("token store failed")
                await ws.close(code)  # still 1011
                return
            if found is None:
                code = 1008
                await ws.close(code)
                return
            name = found
            engine = engine_holder.engine
            if open_streams >= max_streams or engine is None:
                code = 1013
                await ws.close(code)
                return
            open_streams += 1
            try:
                code = await serve_stream(
                    ws, engine, scheduler, preferred=settings.preferred_language,
                    fallback=settings.fallback_language, idle_s=stream_idle_s)
            finally:
                open_streams -= 1
        except WebSocketDisconnect as e:
            code = e.code
        except Exception as e:
            log.error("stream failed: %s", type(e).__name__)
            code = 1011
            try:
                await ws.close(code)
            except Exception:
                pass
        finally:
            log.info("app=%s route=/v1/stream seconds=%.3f code=%d",
                     name, time.monotonic() - started, code)

    return app
