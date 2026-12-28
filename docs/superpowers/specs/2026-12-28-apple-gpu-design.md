# Apple GPU support: design

**Intent.** On an Apple Silicon Mac, people can choose the GPU in
`transcribe setup` and get their text in about half the time.

**Goals.** Setup offers `apple` as a device. The CPU stays the suggestion.

**Non-goals.** Suggesting `apple` by itself, falling back to the CPU while the
service runs, Intel Macs, another speech engine (MLX). Linux does not change.

## What we measured

Apple M2, 8 GB, macOS 27.2.1, CTranslate2 4.9.5, a 60-second Italian clip.
Language detection plus text, as the service does for a clip:

| | 5 s piece | 60 s clip |
|---|---|---|
| `small`, GPU `float16` | 1.2 s | 4.9 s |
| `turbo`, GPU `float16` | 3.5 s | 13.1 s |
| `turbo`, CPU `int8` | 11.5 s | 26.2 s |

`small` through the service took 9.0 s on the CPU and 4.7 s on the GPU.
`turbo` failed once with `IndexError: vector`, cause unknown, after other models
had been loaded in the same process; it did not fail again. On the GPU without
word timings it also got a word wrong and added words at the end; the CPU did
not. `float32` was slower and made the same mistakes.

## Approaches

1. **Opt-in (chosen).** Setup offers `apple` but suggests `cpu`. CTranslate2
   calls its Apple backend experimental, and we have tested one Mac.
2. Suggested: faster for everyone at once, with that risk for everyone.
3. README only: editing the config by hand, which the next setup undoes.

## Design

- The device question lists `apple` only on macOS with an arm64 Python. The
  suggestion is `cpu`, except when the saved device is already the Apple GPU:
  then it is `apple`, so running setup again does not switch back unnoticed.
- `apple` saves `device: "mps"`, `compute_type: "float16"`. The suggested model
  is `small` and the clip limit 240 seconds, both as on the CPU. A model chosen
  earlier is kept, by the existing rule.
- Choosing it prints one line: this support is experimental in CTranslate2, and
  running setup again with `cpu` goes back. If the self-test fails, the same
  advice follows the error.
- `pyproject.toml` requires `ctranslate2>=4.9.4` on Apple Silicon only. Linux
  keeps its own builds, such as the ROCm wheel.
- `/healthz`, the service file and the API do not change.
- README: the device, the measured speed, and that `turbo`
  (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`) can be typed as the model but is
  slower, too slow for live dictation on an M2, and has the
  problems above. One line in the changelog.

## Checks

- Unit tests: the question on Linux, an Intel Mac and Apple Silicon; the saved
  settings; the suggestions after an earlier CPU or Apple setup; a failed
  self-test.
- On the Mac, before merging: setup with `apple`; then the service transcribes
  clips for about 15 minutes, with live dictation among them. Every answer must
  succeed and the text must stay the same for the same clip.
