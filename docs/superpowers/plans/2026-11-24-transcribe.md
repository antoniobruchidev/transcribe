# transcribe Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A standalone speech-to-text service that loads Whisper once per computer and serves finished clips (OpenAI-compatible) and live streams (partial/final) to any app holding a token.

**Architecture:** One Python process: FastAPI + uvicorn in front, faster-whisper in-process behind an `Engine` seam, one GPU worker thread fed by a priority scheduler (clips before stream passes). Live streams run a pure LocalAgreement-2 state machine over a rolling buffer. A `transcribe` CLI covers `serve`, `setup`, `download` and `token`.

**Tech Stack:** Python ≥ 3.11, FastAPI, uvicorn, python-multipart, faster-whisper 1.2.1, av < 19, numpy, huggingface_hub, pytest + httpx (TestClient).

**Spec:** `docs/superpowers/specs/2026-11-24-transcribe-design.md`

## Global Constraints

- Distribution name `transcribe-service`; import package `transcribe`; console command `transcribe`. Licence MIT.
- Config dir `~/.config/transcribe/` (`config.json`, `tokens.json` mode 0600), overridable by env `TRANSCRIBE_CONFIG_DIR` (tests always set it).
- Defaults: bind `127.0.0.1`, port `7390`, model `Systran/faster-whisper-large-v3`, device `cpu`, compute type `int8`, `preferred_language` `null` until setup, `fallback_language` `"en"`.
- Binding anything other than loopback without `tls_cert` + `tls_key` is refused at start.
- Every route except `GET /healthz` requires `Authorization: Bearer <token>` (the stream also accepts `?token=`). Tokens stored as SHA-256 hex; compare with `hmac.compare_digest` on bytes.
- Clip cap 25 MB (25 * 1024 * 1024 bytes) → 413; clip timeout 120 s covering queue wait + run → 504; at most 8 queued clips → 503 with `Retry-After: 5`.
- Streams: PCM s16le 16 kHz mono; at most 8 open → close code 1013; 60 s without audio → closed with 1000 after a final flush; rolling buffer never above 30 s.
- Errors on HTTP routes use OpenAI's shape: `{"error": {"message": str, "type": str, "code": str|null}}`.
- `serve` sets `HF_HUB_OFFLINE=1` before importing faster-whisper; a missing model fails start with a message naming `transcribe download`.
- `vad_filter=True` on every decode. No speech → empty text, never an error.
- Audio and transcripts are never logged or written to disk; logs name the app (token owner), route, duration and status only.
- The repo is public: no private app names, hostnames or IPs in code, tests or docs.

## Review Focus

1. A client that disconnects while its clip waits in the queue: the job must be dropped and never run (Task 4 test `test_cancelled_clip_never_runs`).
2. An upload that is not audio (text file, truncated webm): 400 `invalid_audio`, not 500, and the worker keeps serving (Task 5 test `test_garbage_audio_is_400_and_worker_survives`).
3. An engine exception mid-job (e.g. GPU out of memory): the job fails, the worker thread survives, the next job runs (Task 4 test `test_engine_error_does_not_kill_worker`).
4. A stream that sends binary frames of odd length (half a sample split across frames): samples must be reassembled, not dropped or misaligned (Task 6 test `test_odd_length_frames_reassemble`).
5. `token revoke` while the service is running: the revoked token is refused on the next request without a restart (Task 2 test `test_revoke_applies_without_restart`).

---

### Task 1: Package skeleton, config and CLI frame

**Files:**
- Create: `pyproject.toml`, `LICENSE` (MIT, "Antonio Bruchi", 2026), `src/transcribe/__init__.py`, `src/transcribe/config.py`, `src/transcribe/cli.py`, `tests/conftest.py`, `tests/test_config.py`, `.gitignore`

**Interfaces:**
- Produces: `config_dir() -> Path`; `@dataclass Settings(host, port, model, device, compute_type, preferred_language, fallback_language, tls_cert, tls_key)`; `load_settings() -> Settings`; `save_settings(s: Settings) -> None`; `cli.main(argv: list[str] | None = None) -> int` with subcommands `serve`, `setup`, `download`, `token` (stubs that later tasks fill).
- `tests/conftest.py` fixture `config_home(tmp_path, monkeypatch)` sets `TRANSCRIBE_CONFIG_DIR`.

- [ ] **Step 1: Write failing tests** in `tests/test_config.py`:
  - `test_defaults_when_no_file`: `load_settings()` equals `Settings(host="127.0.0.1", port=7390, model="Systran/faster-whisper-large-v3", device="cpu", compute_type="int8", preferred_language=None, fallback_language="en", tls_cert=None, tls_key=None)`.
  - `test_round_trip`: save then load returns the same values.
  - `test_unknown_keys_ignored`: a `config.json` with `{"port": 8000, "bogus": 1}` loads with `port == 8000`.
  - `test_cli_help_lists_subcommands`: `main(["--help"])` raises `SystemExit(0)` and the captured output names `serve`, `setup`, `download`, `token`.
- [ ] **Step 2: Run** `pytest tests/test_config.py -v` → FAIL (module missing).
- [ ] **Step 3: Implement.** `pyproject.toml`: name `transcribe-service`, `requires-python = ">=3.11"`, deps `fastapi>=0.115`, `uvicorn>=0.32`, `python-multipart>=0.0.9`, `faster-whisper==1.2.1`, `av>=11,<19`, `numpy`, `huggingface_hub`; dev extras `pytest`, `httpx`; script `transcribe = "transcribe.cli:main"`; src layout. faster-whisper is imported lazily (only in the real engine), so tests never load it.
- [ ] **Step 4: Run** `pytest -v` → PASS.
- [ ] **Step 5: Commit** `feat: package skeleton, settings and CLI frame`.

### Task 2: Per-app tokens

**Files:**
- Create: `src/transcribe/tokens.py`, `tests/test_tokens.py`
- Modify: `src/transcribe/cli.py` (`token add|list|revoke`)

**Interfaces:**
- Produces: `class TokenStore(path: Path)` with `add(app: str) -> str` (returns the new token once; refuses an existing app name with `ValueError`), `revoke(app: str) -> bool`, `apps() -> list[str]`, `check(token: str) -> str | None` (returns the app name). `check` re-reads the file when its mtime (ns) or size changed. Tokens: `secrets.token_urlsafe(32)`; app names `[a-z0-9][a-z0-9_-]{0,31}`.

- [ ] **Step 1: Write failing tests:**
  - `test_add_then_check_returns_app`
  - `test_file_holds_only_hashes_and_is_0600`: raw token absent from the file text; `stat().st_mode & 0o777 == 0o600`.
  - `test_wrong_token_is_none`, `test_empty_token_is_none`
  - `test_revoke_applies_without_restart`: store A serving, store B (same path) revokes → `A.check(tok) is None`.
  - `test_add_applies_without_restart`
  - `test_duplicate_app_refused`, `test_bad_app_name_refused` (`"Bad Name"`)
  - `test_cli_token_add_prints_token_once` and `test_cli_token_list_shows_apps_not_tokens`.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with atomic writes (temp file + `os.replace`, created with 0600).
- [ ] **Step 4: Run** `pytest tests/test_tokens.py -v` → PASS.
- [ ] **Step 5: Commit** `feat: per-app tokens with live reload`.

### Task 3: Engine seam and the language rule

**Files:**
- Create: `src/transcribe/engine.py`, `src/transcribe/languages.py`, `tests/fakes.py`, `tests/test_languages.py`

**Interfaces:**
- Produces:
  - `@dataclass Segment(id: int, start: float, end: float, text: str, avg_logprob: float, no_speech_prob: float, compression_ratio: float, temperature: float, tokens: list[int])`
  - `@dataclass Result(text: str, language: str, duration: float, segments: list[Segment])`
  - `class Engine(Protocol)`: `detect(audio: np.ndarray) -> str` (language code; `""` when no speech) and `decode(audio: np.ndarray, language: str, prompt: str | None) -> Result`. Audio is float32 mono 16 kHz.
  - `decode_audio(data: bytes) -> np.ndarray` in `engine.py` (via faster-whisper's `decode_audio` on a `BytesIO`; raises `InvalidAudio` on failure).
  - `class FasterWhisperEngine(model, device, compute_type)` implementing `Engine` with `vad_filter=True`; `detect` uses `model.detect_language` (or a first-segment-free `transcribe` call's `info.language`), returning `""` when VAD finds no speech.
  - `languages.choose(detected: str, preferred: str | None, fallback: str) -> str`: preferred if detected == preferred; else fallback; when `preferred is None` return detected (or fallback if detected is `""`).
  - `languages.transcribe_clip(engine, audio, *, forced: str | None, preferred, fallback, prompt=None) -> Result`: forced → decode in it; else `choose(engine.detect(audio), …)` then decode once.
  - `tests/fakes.py`: `FakeEngine(script)` — deterministic detect/decode from a dict keyed by audio length or a callable; records calls; can be told to raise or block on an `threading.Event`.

- [ ] **Step 1: Write failing tests:**
  - `test_preferred_detected_stays` (`choose("it","it","en") == "it"`), `test_other_goes_to_fallback` (`choose("de","it","en") == "en"`), `test_english_preferred_has_no_second_language` (`choose("fr","en","en") == "en"`), `test_no_preference_keeps_detected`.
  - `test_forced_skips_detect`: `FakeEngine.detect` never called when `forced="it"`.
  - `test_clip_decoded_once`: one `decode` call with the chosen language.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: engine seam and language rule`.

### Task 4: GPU scheduler

**Files:**
- Create: `src/transcribe/scheduler.py`, `tests/test_scheduler.py`

**Interfaces:**
- Consumes: `Engine` (Task 3).
- Produces: `class Scheduler(max_clips: int = 8)` with `start()`, `stop()`; `async submit_clip(fn: Callable[[], T], timeout: float = 120) -> T` (raises `QueueFull`, `ClipTimeout`; cancellation of the awaiting task drops a not-yet-started job); `async submit_pass(stream_id: str, fn: Callable[[], T]) -> T | None` (one pending pass per stream: a newer submit replaces a waiting one, whose awaiter gets `None`); `forget_stream(stream_id)`. One daemon thread runs jobs: all waiting clips (FIFO) before any pass; passes round-robin across streams. A running job is never interrupted. `fn` exceptions propagate to the awaiter only.

- [ ] **Step 1: Write failing tests** (FakeEngine/blocking callables, `asyncio` via `pytest`'s `asyncio.run` helpers — no extra plugin):
  - `test_clip_runs_before_waiting_passes`: block the worker, queue pass p1, then clip c1; release → order `[c1, p1]`.
  - `test_passes_round_robin`: streams A, B each submit; order alternates.
  - `test_newer_pass_replaces_waiting_one`: older awaiter gets `None`, only the newer runs.
  - `test_ninth_clip_is_queue_full` (with the worker blocked).
  - `test_timeout_covers_queue_wait`: `timeout=0.2` while blocked → `ClipTimeout`, and the job never runs later.
  - `test_cancelled_clip_never_runs`.
  - `test_engine_error_does_not_kill_worker`: first fn raises `RuntimeError`, awaiter sees it, second job runs.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (thread + `queue`/condition; results delivered with `loop.call_soon_threadsafe`). **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: single-thread GPU scheduler with clip priority`.

### Task 5: HTTP app — health, models, OpenAI-compatible clips

**Files:**
- Create: `src/transcribe/app.py`, `tests/test_app_clips.py`

**Interfaces:**
- Consumes: `Settings`, `TokenStore`, `Engine`, `Scheduler`, `transcribe_clip`, `decode_audio`.
- Produces: `create_app(settings: Settings, tokens: TokenStore, engine_holder: EngineHolder) -> FastAPI` where `EngineHolder` has `.engine: Engine | None` and `.error: str | None` (set by `serve` once loading ends), and the app owns a `Scheduler` started/stopped in lifespan. Routes:
  - `GET /healthz` → `{"ok": true, "model": settings.model, "loaded": bool}` (no token; `ok` false with `error` when loading failed).
  - `GET /v1/models` → `{"object": "list", "data": [{"id": settings.model, "object": "model", "owned_by": "transcribe"}]}`.
  - `POST /v1/audio/transcriptions` (multipart: `file`, `model`, `language`, `response_format`, `prompt`) → `json`: `{"text"}`; `text`: `text/plain`; `verbose_json`: `{"task": "transcribe", "language", "duration", "text", "segments": [...]}` with the Segment fields.
  - Errors: 401 `invalid_api_key`; 400 `invalid_audio` / `invalid_request_error` (missing file, bad `response_format`, bad `language` not matching `^[a-z]{2,3}$`); 413 `file_too_large`; 503 `model_loading` (engine not ready) or `queue_full` (+`Retry-After: 5`); 504 `timeout`.
  - The 25 MB cap is enforced while reading the body (reject early on `Content-Length` > cap; count bytes otherwise).
  - One log line per request: app name, route, bytes, seconds, status.

- [ ] **Step 1: Write failing tests** (TestClient, FakeEngine, `decode_audio` monkeypatched to return a fixed array for b"AUDIO" and raise `InvalidAudio` otherwise):
  - `test_healthz_needs_no_token_and_reports_loaded`
  - `test_models_needs_token` (401 without, 200 with)
  - `test_clip_json_text_and_verbose_formats`
  - `test_language_param_forces_language`
  - `test_bad_token_is_401_openai_shape`
  - `test_too_large_is_413` (Content-Length over cap; and a chunked body over cap)
  - `test_garbage_audio_is_400_and_worker_survives` (then a good clip returns 200)
  - `test_model_loading_is_503`
  - `test_queue_full_is_503_with_retry_after`
  - `test_logs_never_contain_text` (caplog: transcript string absent)
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: OpenAI-compatible clip endpoint`.

### Task 6: Live streams

**Files:**
- Create: `src/transcribe/stream.py`, `tests/test_stream_agreement.py`, `tests/test_stream_ws.py`
- Modify: `src/transcribe/app.py` (`WS /v1/stream`)

**Interfaces:**
- Consumes: `Engine`, `languages.choose`, `Scheduler.submit_pass`.
- Produces:
  - `class StreamState(preferred, fallback, forced: str | None, max_buffer_s: float = 30.0)`: `feed(pcm: bytes) -> None` (s16le; keeps an odd trailing byte for the next frame); `ready_for_pass() -> bool` (≥ 1 s of new audio since the last pass); `run_pass(engine) -> list[dict]` returns events `{"partial": str}` / `{"final": str}`; `flush(engine) -> list[dict]` finalises the rest.
  - LocalAgreement-2: words equal between this pass and the previous over the uncommitted region are committed as `final` (whole words, joined with spaces); the rest is the `partial`. After committing text ending in `.`, `?` or `!`, the buffer is trimmed to the end time of that segment. If the buffer would exceed `max_buffer_s`, the oldest uncommitted text is committed as final and the buffer trimmed.
  - Language per sentence: the language for the window being agreed on is chosen (`choose(engine.detect(window), …)`) when the window starts and held until its sentence is committed; then the next window chooses again. `forced` skips detection for the whole stream.
  - WS protocol exactly as in the spec: token via header or `?token=`; optional first text frame `{"language": "xx"}` or `{}`; binary audio frames; `{"end": true}` → remaining `final`s then `{"done": true}` and close 1000; > 8 streams → close 1013; 60 s without audio → flush then close 1000; bad token → close 1008 before accepting audio.

- [ ] **Step 1: Write failing tests:**
  - Agreement (pure, scripted FakeEngine returning given word lists per pass): `test_words_confirmed_by_two_passes_become_final`, `test_final_never_repeats_or_changes`, `test_partial_is_unconfirmed_tail`, `test_buffer_trimmed_after_sentence_end`, `test_buffer_never_exceeds_30s`, `test_language_held_within_sentence_and_rechosen_after`, `test_mixed_italian_english_sentences` (sentence 1 detected `it`, sentence 2 `en` → decoded in `it` then `en`), `test_forced_language_never_detects`, `test_odd_length_frames_reassemble`, `test_silence_gives_no_events`.
  - WS (TestClient websockets): `test_stream_bad_token_closes_1008`, `test_stream_query_token_accepted`, `test_end_flushes_then_done`, `test_ninth_stream_refused_1013`, `test_idle_stream_closed` (idle timeout injectable, e.g. 0.2 s in tests).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat: live streams with partial and final text`.

### Task 7: `transcribe serve`

**Files:**
- Create: `src/transcribe/serve.py`, `tests/test_serve.py`
- Modify: `src/transcribe/cli.py`

**Interfaces:**
- Consumes: `load_settings`, `TokenStore`, `create_app`, `FasterWhisperEngine`.
- Produces: `check_bind(settings) -> None` (raises `SystemExit` with message `"refusing to listen on <host> without TLS: set tls_cert and tls_key"`); `serve(settings, *, engine_factory=FasterWhisperEngine) -> None`: sets `HF_HUB_OFFLINE=1`, starts uvicorn (with `ssl_certfile`/`ssl_keyfile` when set) and loads the engine in a background thread so `/healthz` answers `loaded: false` meanwhile; a load failure sets `EngineHolder.error` to a message naming `transcribe download` and exits the process non-zero after logging it. CLI flags `--host`, `--port`, `--tls-cert`, `--tls-key` override config.

- [ ] **Step 1: Write failing tests:** `test_loopback_without_tls_ok`, `test_all_interfaces_without_tls_refused` (`0.0.0.0`, `::`, a LAN-style address), `test_non_loopback_with_tls_ok`, `test_offline_env_set_before_engine`, `test_missing_model_message_names_download` (engine_factory raising), `test_healthz_loaded_false_while_loading` (factory blocks on an Event).
- [ ] **Step 2–4:** Run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `feat: serve with TLS rule and background model load`.

### Task 8: `transcribe setup` and `transcribe download`

**Files:**
- Create: `src/transcribe/setup_cmd.py`, `tests/test_setup.py`
- Modify: `src/transcribe/cli.py`

**Interfaces:**
- Consumes: `Settings`, `save_settings`.
- Produces: `run_setup(ask: Callable[[str], str], say: Callable[[str], None], runner: Callable[[list[str]], int], downloader: Callable[[str], Path], tester: Callable[[Settings], str]) -> int` and `run_download(model, downloader)`. Steps, in order:
  1. Device: `cpu` / `nvidia` / `amd`. For a GPU, `say` the CTranslate2 releases URL (`https://github.com/OpenNMT/CTranslate2/releases`) and what to download; `ask` for the local wheel path (must exist and end in `.whl`); run `uv tool install --reinstall transcribe-service --with <wheel>` through `runner` (when running from a checkout, `uv tool install --reinstall <checkout> --with <wheel>`). Device `cuda`, compute `float16` for both GPUs.
  2. Preferred language: `ask` with a short list (`it, en, es, fr, de, pt`; any ISO-639-1 code accepted), after `say`ing exactly: `"A clip recognised as anything other than <lang> is transcribed again in English."` (omitted when the choice is `en`).
  3. Model (default shown) and compute type (default by device); `downloader(model)` (real one: `huggingface_hub.snapshot_download`).
  4. `tester(settings)` transcribes one second of silence-plus-tone to prove the build loads; failure prints the error and returns 1 without writing the unit.
  5. Optional systemd unit: writes `~/.config/systemd/user/transcribe.service` (`ExecStart=<path to transcribe> serve`, `Restart=on-failure`, `WantedBy=default.target`) and prints the `systemctl --user enable --now transcribe` command (does not run it).
  6. `save_settings` before the test, so a failed test still leaves the choices.
- [ ] **Step 1: Write failing tests** with scripted `ask`, recording `say`/`runner`: `test_cpu_setup_writes_config_no_install`, `test_amd_setup_installs_given_wheel`, `test_wheel_path_must_exist`, `test_language_rule_explained`, `test_english_has_no_rule_line`, `test_failed_test_transcription_returns_1_and_skips_unit`, `test_unit_file_contents`, `test_download_calls_downloader_with_model`.
- [ ] **Step 2–4:** Run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit** `feat: interactive setup and model download`.

### Task 9: Docs, changelog and an end-to-end check on the real GPU

**Files:**
- Create: `README.md`, `CHANGELOG.md`, `CLAUDE.md`, `docs/stream-protocol.md`

- [ ] **Step 1:** `README.md`: what it is (one model per computer, shared by apps), install (`uv tool install git+<repo url>` / from a checkout), `transcribe setup` walkthrough including the GPU wheel and the language rule, tokens (`token add <app>` per app), TLS for the tailnet (`--host 0.0.0.0 --tls-cert … --tls-key …`), systemd, the clip endpoint with a `curl` example and an OpenAI Python client example (`base_url="http://127.0.0.1:7390/v1"`), limits table (25 MB, 120 s, 8 clips, 8 streams, 60 s idle, 30 s buffer). Hostnames in examples use `my-box.example.ts.net`.
- [ ] **Step 2:** `docs/stream-protocol.md`: frames both ways, audio format, partial vs final, per-sentence language, close codes (1000, 1008, 1013), a minimal Python client.
- [ ] **Step 3:** `CHANGELOG.md` (Keep a Changelog, `## [Unreleased]` → `### Added` with one line per user-visible capability) and `CLAUDE.md` with the same changelog rule eyeball uses (copy `/media/dev/eyeball_tracker/CLAUDE.md`'s Changelog section).
- [ ] **Step 4: End-to-end on the owner's machine (controller runs this, not a subagent):** install from the checkout into a fresh `uv tool` env with the ROCm wheel the owner already has, run `transcribe setup` choices non-interactively via a scripted run or by writing `config.json` (`device: "cuda"`, `compute_type: "float16"`, `preferred_language: "it"`), `transcribe token add smoke`, `transcribe serve`, then `curl -H "Authorization: Bearer …" -F file=@<a short Italian clip> http://127.0.0.1:7390/v1/audio/transcriptions`. Expected: Italian text in under ~5 s after the model is loaded, and `rocm-smi`/`/healthz` show one loaded model. Stop the service after.
- [ ] **Step 5: Commit** `docs: README, stream protocol, changelog`.
