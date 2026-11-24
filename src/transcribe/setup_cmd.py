"""Interactive first-time setup and model download."""
from __future__ import annotations

import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable

from transcribe.config import Settings, load_settings, save_settings

CT2_RELEASES = "https://github.com/OpenNMT/CTranslate2/releases"
LANGUAGES = ("it", "en", "es", "fr", "de", "pt")
DEVICES = ("cpu", "nvidia", "amd")


def detect_gpu() -> str:
    if shutil.which("rocm-smi") or Path("/dev/kfd").exists():
        return "amd"
    if shutil.which("nvidia-smi"):
        return "nvidia"
    return "cpu"


def capture_output(cmd: list[str]) -> str:
    import subprocess

    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def _checkout() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    pyproject = root / "pyproject.toml"
    if pyproject.is_file() and 'name = "transcribe-service"' in pyproject.read_text():
        return root
    return None


def _executable() -> str:
    found = shutil.which("transcribe")
    return found if found else str(Path(sys.argv[0]).resolve())


def _choose(ask, prompt: str, default: str, valid: Callable[[str], bool]) -> str:
    while True:
        answer = ask(f"{prompt} [{default}]: ").strip() or default
        if valid(answer):
            return answer


def _ask_wheel(ask, say) -> str:
    while True:
        path = ask("Path to the downloaded CTranslate2 wheel (.whl): ").strip()
        if path.endswith(".whl") and Path(path).expanduser().is_file():
            return str(Path(path).expanduser())
        say(f"{path!r} is not an existing .whl file.")


def _unit_text(executable: str) -> str:
    return (
        "[Unit]\n"
        "Description=transcribe speech-to-text service\n"
        "After=network.target\n\n"
        "[Service]\n"
        f"ExecStart={executable} serve\n"
        "Restart=on-failure\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def run_setup(ask: Callable[[str], str], say: Callable[[str], None],
              runner: Callable[[list[str]], int], downloader: Callable[[str], Path],
              tester: Callable[[Settings], str], *,
              detect_gpu: Callable[[], str] = detect_gpu,
              capture: Callable[[list[str]], str] = capture_output) -> int:
    settings = load_settings()
    executable = _executable()
    installed_bin: str | None = None

    device = _choose(ask, "Device (cpu, nvidia, amd)", detect_gpu(), lambda a: a in DEVICES)
    if device == "cpu":
        settings = replace(settings, device="cpu", compute_type="int8")
    else:
        say(f"A GPU build of CTranslate2 is needed. Download the wheel for your system "
            f"from {CT2_RELEASES} ({'ROCm' if device == 'amd' else 'CUDA'} build, "
            f"matching your Python version).")
        wheel = _ask_wheel(ask, say)
        target = str(_checkout() or "transcribe-service")
        if runner(["uv", "tool", "install", "--reinstall", target, "--with", wheel]) != 0:
            say("Installing the GPU build failed.")
            return 1
        settings = replace(settings, device="cuda", compute_type="float16")
        # the install lives in uv's tool environment; test and run that binary
        bin_dir = capture(["uv", "tool", "dir", "--bin"]).strip()
        installed_bin = executable = str(Path(bin_dir) / "transcribe")

    say(f"Preferred language: one of {', '.join(LANGUAGES)}, or any ISO-639-1 code.")
    default_lang = settings.preferred_language or "en"
    lang = _choose(ask, "Preferred language", default_lang,
                   lambda a: len(a) == 2 and a.isascii() and a.isalpha() and a.islower())
    if lang != "en":
        say(f"A clip recognised as anything other than {lang} is transcribed again in English.")
    settings = replace(settings, preferred_language=lang)

    model = _choose(ask, "Model", settings.model, bool)
    compute = _choose(ask, "Compute type", settings.compute_type, bool)
    settings = replace(settings, model=model, compute_type=compute)

    say(f"Downloading {model} ...")
    downloader(model)
    save_settings(settings)

    say("Testing the build with a short transcription ...")
    if installed_bin is not None:
        if runner([installed_bin, "selftest"]) != 0:
            say("Test transcription failed (see above).")
            return 1
    else:
        try:
            tester(settings)
        except Exception as e:  # any load/decode failure means the build is unusable
            say(f"Test transcription failed: {e}")
            return 1
    say("Test transcription succeeded.")

    if ask("Install a systemd user unit? [y/N]: ").strip().lower() in ("y", "yes"):
        unit = Path.home() / ".config" / "systemd" / "user" / "transcribe.service"
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(_unit_text(executable))
        say(f"Wrote {unit}. Start it with: systemctl --user enable --now transcribe")
    return 0


def run_download(model: str, downloader: Callable[[str], Path]) -> int:
    path = downloader(model)
    print(f"{model} downloaded to {path}")
    return 0


def real_tester(settings: Settings) -> str:
    """Decode a second of tone plus silence with the VAD off, so the encoder
    and decoder really run on the chosen device."""
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel(settings.model, device=settings.device,
                         compute_type=settings.compute_type)
    t = np.arange(4000) / 16000
    audio = np.zeros(16000, dtype=np.float32)
    audio[:4000] = 0.3 * np.sin(2 * np.pi * 440 * t)
    segments, _info = model.transcribe(audio, language=settings.preferred_language or "en",
                                       vad_filter=False)
    return "".join(seg.text for seg in segments)
