# transcribe — design

Date: 2026-11-24. Status: draft for the owner's approval.

## Intent

Speech to text as a service of its own. One process per computer loads
Whisper once, keeps it in memory, and serves every app that needs
transcription: eyeball first, then the owner's other apps (a meeting
listener among them), on the same computer or over the tailnet.

Why now: every eyeball server today starts its own Whisper worker, so two
repos using voice hold two copies of large-v3 on the GPU (about 3 GB each in
float16), and an app that wants transcription has to run eyeball to get it.

The project is public, MIT licensed. Anyone who installs eyeball and wants
voice installs transcribe on their own computer next to it.

## Goals

- One loaded model per computer, shared by every client.
- Finished clips: send an audio file, get its text. Exposed as an
  OpenAI-compatible endpoint so clients can use a stock OpenAI client library.
- Live audio: stream audio while someone speaks, get **partial** text (may
  still change) and **final** text (never changes) back.
- Clips are served before live chunks when both wait for the GPU.
- Reachable from the same computer and from other machines on the tailnet,
  with a token per app and TLS.
- The owner's language rule kept: a preferred language chosen at install,
  English as the fallback.

## Non-goals

- Text to speech (eyeball's spoken replies stay on the phone).
- Translation, speaker diarization, timestamps beyond what the OpenAI
  `verbose_json` shape carries.
- More than one model loaded at once, or more than one GPU.
- A web UI.
- Serving the public internet. It is for one person's computers.

## Anti-goals (a failure even if it technically works)

- Two copies of the model in memory on one computer.
- A clip or a stream that reaches the network for a model download at serve
  time: the model loads from the local cache only.
- A live stream that makes a waiting clip wait behind a backlog of chunks.
- An app that can transcribe without a token, or a token compared in a way
  that leaks timing.
- Audio or transcripts written to logs or disk beyond the request's lifetime.
- transcribe depending on eyeball, or eyeball's voice silently running the
  wrong thing when transcribe is missing.

## Constraints

- Python, FastAPI + uvicorn (the stack eyeball uses), faster-whisper
  in-process. The service runs in the Python environment that holds the
  GPU build of CTranslate2.
- Tested target: the owner's AMD GPU with the ROCm CTranslate2 wheel
  (`device: "cuda"`, `compute_type: "float16"`), faster-whisper 1.2.1, `av`
  pinned below 19 (av 19 breaks faster-whisper 1.2.1). CPU and NVIDIA must
  also work.
- No private names, hostnames or IPs in the repo: it is public.
- Linux systemd user unit as the supported way to keep it running.

## Approaches

1. **One Python process with Whisper inside (chosen).** A small web server
   in the same Python as Whisper; one GPU thread fed by a priority queue.
   One process to start and supervise. Cost: the installer has to handle GPU
   builds.
2. Thin server plus a separate Whisper process, as eyeball does today. Reuses
   the existing worker, but means two processes and a protocol between them;
   that split existed only so eyeball would not depend on Whisper.
3. An existing project (e.g. speaches, OpenAI-compatible). Nothing to build
   for the basics, but no clip-over-stream priority, no per-app tokens, no
   language rule without a fork.

The owner picked 1, keeping 3's idea of an OpenAI-compatible clip endpoint.

## Design

### Endpoints

- `POST /v1/audio/transcriptions` — OpenAI-compatible multipart form:
  `file` (required), `model` (accepted and ignored: the service has one
  model), `language` (optional ISO-639-1; forces that language),
  `response_format` (`json` default, `text`, `verbose_json`), `prompt`
  (passed to Whisper as the initial prompt). Reply `{"text": "..."}` for
  `json`. Errors use OpenAI's shape: `{"error": {"message", "type", "code"}}`.
  Clip size cap 25 MB (OpenAI's own limit) → 413.
- `GET /v1/models` — lists the one loaded model, so OpenAI clients that probe
  it work.
- `WS /v1/stream` — live audio, described below.
- `GET /healthz` — no token; `{"ok": true, "model": ..., "loaded": bool}`.
  Answers before the model is loaded, so a supervisor can tell "starting"
  from "down".

### Live stream protocol

- Client connects with the token (header `Authorization: Bearer …`, or
  `?token=` for clients that cannot set websocket headers).
- First text frame: `{"language": "it"}` or `{}`; optional, defaults apply.
- Then binary frames: raw PCM, 16 kHz, mono, signed 16-bit little-endian,
  any frame size.
- Server sends text frames `{"partial": "..."}` and `{"final": "..."}`. A
  `final` never changes; each `partial` replaces the previous partial.
- Client sends text `{"end": true}` (or closes) to flush: the server
  finalises what is left and replies `{"final": ...}` then `{"done": true}`.
- Algorithm: a rolling audio buffer re-transcribed about once a second;
  words that agree between two consecutive passes are committed (the
  LocalAgreement-2 approach used by whisper_streaming). The buffer is cut
  after committed sentence ends and never exceeds 30 s.
- Per stream, at most one chunk job waits in the queue: a newer pass replaces
  a waiting older one, so a slow GPU means coarser updates, not a backlog.
- Stream language (owner's choice: meetings mix Italian and English): the
  rule applies per committed sentence, not per stream. Each sentence-sized
  window is detected on its own; recognised as the preferred language it is
  decoded in it, anything else is decoded in the fallback (English). Within
  the window being agreed on, the language stays fixed between the two
  agreeing passes, so a partial does not flip mid-sentence. A very short
  sentence ("ok", "sì") may occasionally land in the wrong language; that is
  the accepted cost. A `{"language": ...}` in the first frame forces that
  language for the whole stream and skips the rule.

### GPU scheduling

One worker thread owns the model. A priority queue: clip jobs first (FIFO
among clips), then stream passes (round-robin among streams). A job already
running is never interrupted. Clip request timeout 120 s → 504.

### Languages

- `transcribe setup` asks for the preferred language (ISO code, with a short
  list of common ones) and explains the rule in one sentence: "A clip
  recognised as anything other than <preferred> is transcribed again in
  English."
- Config: `preferred_language` and `fallback_language` (`en`). If the
  preferred language is English there is no fallback pass.
- A request's `language` forces that language and skips the rule.

### Tokens

- One token per app: `transcribe token add <app>` prints the token once;
  `transcribe token list`; `transcribe token revoke <app>`.
- Stored as SHA-256 hashes in `~/.config/transcribe/tokens.json` (mode
  0600); compared with `hmac.compare_digest` on bytes.
- Every endpoint except `/healthz` requires a token, on loopback too.
- Logs name the app (from its token), never the audio or the text.

### Network and TLS

- Default bind `127.0.0.1`, default port 7390.
- `--tls-cert` / `--tls-key` (or the same keys in config) serve HTTPS/WSS.
- Binding anything other than loopback without TLS is refused at start.

### Install and run

- `uv tool install transcribe` (or from a checkout), then `transcribe setup`,
  interactive:
  1. Device: CPU, NVIDIA (CUDA), or AMD (ROCm). NVIDIA needs no install
     step: the PyPI CTranslate2 wheel is already a CUDA build, and setup says
     cuBLAS for CUDA 12 and cuDNN 9 must be on the system, then relies on the
     self-test. For ROCm it installs the wheel from CTranslate2's GitHub
     releases, which setup asks the user to download or point at (setup never
     fetches unpinned binaries itself), into the tool's environment.
  2. Preferred language, with the fallback rule explained.
  3. Model (default `Systran/faster-whisper-large-v3`) and compute type,
     then downloads it to the Hugging Face cache.
  4. Optionally writes and enables `~/.config/systemd/user/transcribe.service`.
- `transcribe serve` loads the model at start (it is a dedicated service;
  no lazy load), with `HF_HUB_OFFLINE=1`.
- `transcribe download` re-fetches or changes the model.
- Config file: `~/.config/transcribe/config.json`.

### Eyeball changes (a separate plan in the eyeball repo)

- Remove `src/eyeball/voice_worker.py` and the subprocess `Transcriber` in
  `src/eyeball/voice.py`; keep `clean_transcript` and `paste_bytes`.
- The server-only `voice` block becomes `{"url": "...", "token": "..."}`
  (token may also come from a file). Eyeball posts each clip to
  `<url>/v1/audio/transcriptions` without `language`, so transcribe's rule
  applies.
- No `voice` block, or transcribe unreachable: voice is off. The mic button
  (dashboard and phone) says voice needs transcribe and links its install
  docs; a request that reaches the server anyway gets a clear error.
- Old keys (`python`, `model`, `device`, `compute_type`, `language`,
  `expect_language`, `fallback_language`) are ignored with one startup
  warning naming them.
- `--voice` keeps meaning "voice enabled".
- Docs (`docs/voice-input.md`) and a CHANGELOG line: "Voice input now uses
  the separate transcribe service, so several apps share one loaded model."

## Settled after the builder check (Claude's calls, owner may override)

- **`verbose_json`:** `text`, `language`, `duration`, and `segments` with
  `id`, `start`, `end`, `text`, `avg_logprob`, `no_speech_prob`,
  `compression_ratio`, `temperature`; `tokens` as faster-whisper gives them.
  No word timestamps.
- **VAD:** `vad_filter=True` on clips (as eyeball today) and on stream passes.
  Audio with no speech gives empty text, not an error.
- **Clip audio:** decoded from memory (`BytesIO`); never written to disk.
  Any format the bundled `av` decodes (webm/opus, m4a, wav, mp3...).
- **Upload cap:** 25 MB counted while the body streams in (and from
  `Content-Length` when present) → 413 without reading the rest.
- **Timeouts and queue:** the clip's 120 s covers queue wait plus run. A
  client that disconnects drops its queued job. At most 8 clips queued; the
  9th gets 503 with `Retry-After`.
- **Streams:** at most 8 open at once (503 beyond). A stream that sends no
  audio for 60 s is closed; no cap on total length.
- **Tokens:** the server re-reads `tokens.json` when its mtime changes, so
  `token add` / `token revoke` apply without a restart. `/v1/models` needs a
  token. No rate limiting.
- **Missing model:** `serve` fails at start with a message naming
  `transcribe download`. `model` in config may also be a local directory.
- **Packaging:** `faster-whisper` and `av<19` are package dependencies. The
  PyPI name `transcribe` is likely taken, so the distribution is
  `transcribe-service` (command still `transcribe`); until it is published,
  install from the git URL or a checkout. For AMD, `setup` prints the
  CTranslate2 release page, takes the path of the wheel the user downloaded,
  and reinstalls from the original install source (the PEP 610
  `direct_url.json`: the same git commit, the same local path, or PyPI) with
  `uv tool install --reinstall <source> --with <wheel>`. For every device it
  then runs a one-second test transcription to prove the build loads.
- **Eyeball:** keeps its own 10 MB clip cap and a 120 s request timeout.
  It probes `<url>/healthz` at start and after a failed request; the voice
  status the dashboard and phone already read reports "transcribe not
  running" or "not configured", and the mic button shows that with a link to
  the transcribe README. The per-clip scratch file goes away. Eyeball's
  changes are a separate plan in the eyeball repo; the transcribe plan
  covers transcribe only.

## Left to the builder

- Internal module layout, test strategy, the exact partial-commit heuristics
  inside the LocalAgreement rule.
- How setup verifies a GPU build actually loads (a tiny test transcription is
  fine).
- Error messages' exact wording, within the shapes above.
