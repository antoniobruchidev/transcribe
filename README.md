# transcribe

A small Whisper speech-to-text service. It loads one model per computer and
shares it between every app that needs transcription, so five apps do not mean
five copies of a multi-gigabyte model in memory.

- OpenAI-compatible clip endpoint: `POST /v1/audio/transcriptions`
- Live streaming over a WebSocket with partial and final text: see
  [docs/stream-protocol.md](docs/stream-protocol.md)
- One token per app, TLS for use over a tailnet, optional background
  service (systemd or launchd)
- Runs on CPU, NVIDIA (CUDA), AMD (ROCm) or, as an experiment, the Apple GPU
  through faster-whisper

Audio and transcripts are never logged or written to disk. Logs name the app,
the route, the duration and the status, nothing else.

## Requirements

- Linux or macOS. The Mac side is tested on an Apple M2 with 8 GB of memory,
  where `small` transcribes a minute of speech in about 9 seconds on the CPU and
  5 on the GPU.
- Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/) to install it.
- With an NVIDIA or AMD GPU the default model is `large-v3`: about 3 GB of disk, and a few GB
  of RAM or GPU memory while it runs. On the CPU or an Apple GPU it is `small`: about
  500 MB of disk, and much less memory.
- Optional: an NVIDIA GPU with CUDA 12, or an AMD GPU with ROCm 7 (see
  [Setup](#setup)). Without one it runs on the CPU, slower.

## Install

```sh
uv tool install git+https://github.com/antoniobruchidev/transcribe
```

or from a checkout:

```sh
git clone https://github.com/antoniobruchidev/transcribe
uv tool install ./transcribe
```

## Setup

```sh
transcribe setup
```

The walkthrough asks for:

1. **Device.** It defaults to what it detects: `amd` when `rocm-smi` or
   `/dev/kfd` exists, `nvidia` when `nvidia-smi` exists, otherwise `cpu`.
   CPU runs the model as `int8`. On an Apple Silicon Mac you can also answer
   `apple` (see [Apple GPU](#apple-gpu-experimental)).
2. **GPU libraries.** NVIDIA and AMD both run as `cuda` / `float16`.
   - **NVIDIA:** nothing to download. The standard CTranslate2 install is
     already a CUDA build, but it needs the CUDA 12 cuBLAS library and cuDNN 9
     on the system (see faster-whisper's
     [GPU notes](https://github.com/SYSTRAN/faster-whisper#gpu)). The
     self-test in step 5 checks that they load.
   - **AMD:** you need a ROCm build of CTranslate2. Download the wheel for your
     system and Python version from
     <https://github.com/OpenNMT/CTranslate2/releases> and give setup its path.
     Without a wheel, answer `cpu` there to set up for the CPU instead.
     Setup reinstalls the tool with that wheel (`uv tool install --reinstall
     ... --with <wheel>`), from the same source you installed it from: the
     same git commit, the same checkout directory, or PyPI.
     The AMD wheels come in the release's `rocm-python-wheels-Linux.zip`, one
     per Python version. Pick the one matching the Python the tool runs on
     (`cp313` for 3.13), or install with that Python from the start:
     `UV_PYTHON=3.13 uv tool install ...`.
3. **Preferred language.** Any two-letter code; `it`, `en`, `es`, `fr`, `de` and
   `pt` are suggested. The rule: a clip recognised as the preferred language is
   transcribed in it; a clip recognised as anything else is transcribed again in
   English (the fallback language). Streams apply the same rule to each
   sentence, once they have heard enough to be sure of its language. With no
   preferred language the detected language is used.
4. **Model and compute type.** Defaults: `Systran/faster-whisper-small` with
   `int8` on CPU, `Systran/faster-whisper-large-v3` with `float16` on GPU (on an
   Apple GPU, `small` with `float16`). A model you chose before stays the
   suggestion. Setup also saves how long a clip may take (`clip_timeout_s`, see
   [Limits](#limits)).
5. It downloads the model, saves `~/.config/transcribe/config.json`, then runs
   a **self-test** in the installed environment, so a build or a missing
   library that cannot load the model on your GPU is caught here and not on
   the first request.
6. It offers to write a background service: a systemd user unit on Linux, a
   launchd agent on macOS (see below).

On Linux, `transcribe setup --service` asks the same questions except the last (so it
needs a terminal too): it writes
the unit and then runs `systemctl --user daemon-reload`, `enable transcribe` and
`restart transcribe` itself, so a service that was already running picks up the
new settings. It then asks the service's `/healthz` for up to 60 seconds and
says it is running only when it answers with your model (or that the model is
still loading). Otherwise setup exits with an error and points to
`journalctl --user -u transcribe`. It does not turn on lingering. If `systemctl`
fails, setup exits with an error; the config and the model are already saved.

The unit keeps `TRANSCRIBE_CONFIG_DIR`, `HF_HOME` and `HF_HUB_CACHE` if they are
set when you run setup, so the service reads the same files. No token is written.

If a unit file of yours is there already and differs from the one setup writes
(or is a symlink), setup first saves it as `transcribe.service.bak` (then
`.bak.1`, and so on) and says where.

On macOS `setup --service` does the same with a launchd agent and `launchctl`:
see [launchd](#launchd-macos).

`transcribe download [model]` fetches a model on its own. `serve` runs fully
offline and refuses to start when the model is missing, naming this command.

### Apple GPU (experimental)

On an Apple Silicon Mac, answer `apple` at the device question. Setup suggests
`cpu` there because CTranslate2 calls its Apple backend experimental; once you
have chosen `apple`, it suggests that. To go back, run setup again and choose
`cpu`. The Python that runs transcribe must be an Apple Silicon one too.

On an M2 with 8 GB, `small` takes about 1.2 seconds for a 5-second clip. For
better text you can type `mobiuslabsgmbh/faster-whisper-large-v3-turbo` as the
model, but there it takes 3.5 seconds, is too slow for live streams, sometimes
adds or changes a word that the CPU gets right, and failed once with
`IndexError: vector` for a reason we don't know.

In a 15-minute test with `small`, every clip gave the same text each time and
nothing failed. Live streams usually finished about 1.5 seconds after the last
word, but one of ten went 20 seconds without an update.

## Tokens

Every route except `GET /healthz` needs a token. Create one per app:

```sh
transcribe token add my-app      # prints the token once
transcribe token list
transcribe token revoke my-app
```

Tokens are stored as SHA-256 hashes in `~/.config/transcribe/tokens.json`
(mode 0600). Send one as `Authorization: Bearer <token>`. Set
`TRANSCRIBE_CONFIG_DIR` to keep the config somewhere else.

## Run

```sh
transcribe serve        # 127.0.0.1:7390
```

`GET /healthz` reports `{"ok": true, "model": ..., "loaded": ...}`; the model
loads in the background, and until it is loaded clips get 503 and streams are
closed with 1013. If the model fails to load it reports
`{"ok": false, "model": ..., "loaded": false, "error": "<what went wrong>"}`
and the service exits. Flags: `--host`, `--port`, `--tls-cert`, `--tls-key`.

### Use it from other machines on a tailnet

Recommended: keep the service on `127.0.0.1:7390` and let Tailscale provide
HTTPS in front of it.

```sh
tailscale serve --bg http://127.0.0.1:7390
```

Clients then use `https://my-box.example.ts.net/v1/...` and
`wss://my-box.example.ts.net/v1/stream`.

Alternative: terminate TLS in the service itself.

```sh
tailscale cert my-box.example.ts.net
transcribe serve --host 0.0.0.0 --tls-cert my-box.example.ts.net.crt \
  --tls-key my-box.example.ts.net.key
```

Binding anything other than loopback without both `--tls-cert` and
`--tls-key` is refused at start.

### systemd

`transcribe setup` can write `~/.config/systemd/user/transcribe.service`, and
`transcribe setup --service` also enables and (re)starts it. To start it by hand,
now and at every boot, even before you log in:

```sh
systemctl --user enable --now transcribe
loginctl enable-linger "$USER"     # start user services at boot, without a login
journalctl --user -u transcribe    # its log
```

The service reads the config when it starts. `setup --service` restarts it; after
a plain `transcribe setup`, run `systemctl --user restart transcribe` yourself.

### launchd (macOS)

`transcribe setup` can write
`~/Library/LaunchAgents/io.github.antoniobruchidev.transcribe.plist`, and
`transcribe setup --service` also (re)starts it and checks that it answers. Run
it while you are logged in on the Mac's desktop. The service starts when you log
in, not at boot, and restarts if it crashes. An earlier file that differs is
saved next to it as `.plist.bak`. After a plain `transcribe setup`, restart a
service that already runs yourself.

```sh
launchctl kickstart -k gui/$(id -u)/io.github.antoniobruchidev.transcribe   # restart
launchctl bootout gui/$(id -u)/io.github.antoniobruchidev.transcribe        # stop until next login
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/io.github.antoniobruchidev.transcribe.plist   # start again
tail -f ~/Library/Logs/transcribe.log                                       # its log
```

macOS does not rotate that log; delete it when it grows too big, then restart
the service. A service that can't start (a missing model, a port in use) is tried
again about every 10 seconds and writes to the log each time, so stop it with
`bootout` until you have fixed the cause.

## Transcribe a clip

```sh
curl -H "Authorization: Bearer $TOKEN" \
  -F file=@clip.wav \
  http://127.0.0.1:7390/v1/audio/transcriptions
```

Form fields: `file` (required; anything ffmpeg-class decoders handle),
`response_format` (`json` default, `text`, `verbose_json`), `language` (a
2-3 letter code; skips detection), `prompt` (text to steer the decoder).
No speech gives an empty `text`, not an error. Errors use OpenAI's shape,
`{"error": {"message", "type", "code"}}`.

With the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7390/v1", api_key="<the app's token>")
with open("clip.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)
```

`GET /v1/models` lists the loaded model.

## Live streaming

Send raw PCM over `/v1/stream` and get partial and final text back. See
[docs/stream-protocol.md](docs/stream-protocol.md); its Python client snippet
needs `websockets>=14`.

## Limits

| Limit | Value | When exceeded |
| --- | --- | --- |
| Clip size | 25 MB | 413 |
| Clip time (queue wait plus run) | `clip_timeout_s`: 240 s on CPU or Apple GPU, 120 s on NVIDIA or AMD | 504 |
| Clips waiting | 8 | 503 with `Retry-After: 5` |
| Open streams | 8 | closed with 1013 |
| Stream idle (no audio) | 60 s | flushed, then closed with 1000 |
| Stream audio buffer | 30 s | oldest words are committed and cut |

`clip_timeout_s` is set in `config.json` and must be a positive number of
seconds. Setup writes the value for your device (240 on a CPU or an Apple GPU,
otherwise 120) and keeps
any other value. A config without it uses 120 s.

## Use it with eyeball

[Eyeball](https://github.com/antoniobruchidev/eyeball) uses this service for
its voice input. With transcribe set up and running on the same machine, run
this once:

```sh
eyeball voice-setup
```

It gives eyeball its own token, kept in `~/.config/eyeball/transcribe.json`.
Then start the dashboards with `eyeball serve --terminal --voice`, or restart
the ones already running, and the microphone button appears.

## Licence

[MIT](LICENSE).
