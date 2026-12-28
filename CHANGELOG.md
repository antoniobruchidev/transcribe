# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- On a Mac, `transcribe setup` can run transcribe as a background service that starts when you log in, and `setup --service` starts it right away.
- On an Apple Silicon Mac you can choose `apple` in `transcribe setup` to transcribe on the GPU, about twice as fast as on the CPU. It is experimental, so setup still suggests the CPU.

### Fixed

- Live dictation no longer turns into English because of an unclear first word: it stays in your preferred language until it is sure of another. In unclear cases the final text can come a few seconds later.

## [0.2.0] - 2026-12-22

### Added

- `transcribe setup --service` asks the usual setup questions, then installs and (re)starts the service itself, checks that it answers, and keeps a copy of a unit file that differs from the new one.

### Changed

- Without a graphics card, setup now suggests the smaller `small` model and lets a clip take 240 seconds instead of 120.

### Fixed

- Setup without a terminal ends with one clear line instead of a traceback.
- On a computer where an AMD card is detected, answering `cpu` at the wheel question sets up for the CPU.
- The systemd service uses the same config and model folders as setup, when you set them with environment variables.
- The systemd service starts when transcribe is installed in a folder with a space in its name.

## [0.1.0] - 2026-12-22

### Added

- One Whisper model per computer, shared by every app that needs speech-to-text.
- Transcribe an audio clip with an OpenAI-compatible endpoint, as JSON, plain text or with segments.
- Live transcription over a WebSocket, with partial text that settles into final text.
- A preferred language with an automatic English fallback, decided per clip and per sentence.
- Runs on CPU, NVIDIA and AMD graphics cards.
- A guided setup that picks the device, installs the AMD (ROCm) build when needed, downloads the model and tests it.
- A separate token for each app, which can be listed and revoked.
- HTTPS for use over a tailnet, either behind Tailscale or with your own certificate.
- An optional systemd user service.
- Limits on clip size, waiting time, queued clips and open streams, so one app cannot starve the rest.

[Unreleased]: https://github.com/antoniobruchidev/transcribe/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/antoniobruchidev/transcribe/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/antoniobruchidev/transcribe/releases/tag/v0.1.0
