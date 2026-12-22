"""Interactive first-time setup and model download."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

from transcribe.config import (
    CPU_CLIP_TIMEOUT_S, CPU_MODEL, GPU_CLIP_TIMEOUT_S, GPU_MODEL, Settings, load_settings,
    saved_keys, save_settings, valid_clip_timeout,
)

CT2_RELEASES = "https://github.com/OpenNMT/CTranslate2/releases"
DIST = "transcribe-service"
UV_DOCS = "https://docs.astral.sh/uv/"
NVIDIA_LIBS = ("NVIDIA needs the CUDA 12 cuBLAS library and cuDNN 9 installed on the system "
               "(see https://github.com/SYSTRAN/faster-whisper#gpu).")
LANGUAGES = ("it", "en", "es", "fr", "de", "pt")
DEVICES = ("cpu", "nvidia", "amd")
START_HINT = "systemctl --user enable --now transcribe"
# restart, so a service that already runs picks up the new unit and config
SERVICE_STEPS = (["daemon-reload"], ["enable", "transcribe"], ["restart", "transcribe"])


def detect_gpu() -> str:
    if shutil.which("rocm-smi") or Path("/dev/kfd").exists():
        return "amd"
    if shutil.which("nvidia-smi"):
        return "nvidia"
    return "cpu"


def capture_output(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def source_from_direct_url(text: str | None) -> str:
    """What to hand `uv tool install` to reinstall this same code, from the
    install's PEP 610 ``direct_url.json`` (absent: installed from PyPI)."""
    if not text:
        return DIST
    info = json.loads(text)
    url = info.get("url", "")
    vcs = info.get("vcs_info")
    if vcs:
        prefix = f"{vcs.get('vcs', 'git')}+"
        url = url if url.startswith(prefix) else prefix + url
        commit = vcs.get("commit_id")
        return f"{url}@{commit}" if commit else url
    if url.startswith("file://"):
        return unquote(urlparse(url).path)  # a local directory, wheel or sdist
    return url or DIST


def install_source() -> str:
    try:
        text = metadata.distribution(DIST).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        text = None
    return source_from_direct_url(text)


def _executable() -> str:
    """The program running now, else the first `transcribe` on PATH."""
    running = Path(sys.argv[0]).resolve()
    if running.name == "transcribe" and running.is_file() and os.access(running, os.X_OK):
        return str(running)
    found = shutil.which("transcribe")
    return found if found else str(running)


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


def _default_model(device: str) -> str:
    return CPU_MODEL if device == "cpu" else GPU_MODEL


def _suggested_model(saved: Settings, keys: set[str], device: str) -> str:
    """The model chosen earlier, else the default for this device. A saved
    model counts as chosen when it differs from what setup suggested when it
    saved it. Versions without ``clip_timeout_s`` suggested large-v3 everywhere."""
    if "model" in keys:
        then = _default_model(saved.device) if "clip_timeout_s" in keys else GPU_MODEL
        if saved.model != then:
            return saved.model
    return _default_model(device)


def _suggested_clip_timeout(saved: Settings, device: str) -> float:
    """Any other value than the two defaults is kept, else the device's default."""
    value = saved.clip_timeout_s
    if valid_clip_timeout(value) and value not in (CPU_CLIP_TIMEOUT_S, GPU_CLIP_TIMEOUT_S):
        return value
    return CPU_CLIP_TIMEOUT_S if device == "cpu" else GPU_CLIP_TIMEOUT_S


def _free_backup(unit: Path) -> Path:
    backup, n = unit.with_name(unit.name + ".bak"), 0
    while os.path.lexists(backup):
        n += 1
        backup = unit.with_name(f"{unit.name}.bak.{n}")
    return backup


def _write_unit(unit: Path, text: str, say: Callable[[str], None]) -> None:
    """Write the unit, first saving one that the person changed or linked."""
    unit.parent.mkdir(parents=True, exist_ok=True)
    link = unit.is_symlink()
    if link or (unit.exists() and unit.read_bytes() != text.encode()):
        backup = _free_backup(unit)
        if link:
            unit.rename(backup)  # keeps the link; its target is never written
        else:
            shutil.copy2(unit, backup)
        say(f"The earlier {unit.name} had changes of its own; it is saved as {backup}.")
    unit.write_text(text)


def _start_service(runner: Callable[[list[str]], int], say: Callable[[str], None]) -> int:
    for step in SERVICE_STEPS:
        cmd = ["systemctl", "--user", *step]
        failed = f"`{' '.join(cmd)}` failed"
        try:
            rc = runner(cmd)
        except OSError as e:
            say(f"{failed}: {e}. The config and model are saved.")
            return 1
        if rc != 0:
            say(f"{failed} (exit {rc}). The config and model are saved. If there is no user "
                "session here, run setup again from a normal login on this computer.")
            return 1
    say('Service enabled and started. To start it at boot before you log in: '
        'loginctl enable-linger "$USER"')
    return 0


def run_setup(ask: Callable[[str], str], say: Callable[[str], None],
              runner: Callable[[list[str]], int], downloader: Callable[[str], Path],
              tester: Callable[[Settings], str], *,
              detect_gpu: Callable[[], str] = detect_gpu,
              capture: Callable[[list[str]], str] = capture_output,
              source: Callable[[], str] = install_source,
              service: bool = False) -> int:
    saved = settings = load_settings()
    keys = saved_keys()
    executable = _executable()
    installed_bin: str | None = None

    device = _choose(ask, "Device (cpu, nvidia, amd)", detect_gpu(), lambda a: a in DEVICES)
    if device == "cpu":
        settings = replace(settings, device="cpu", compute_type="int8")
    elif device == "nvidia":
        # the standard CTranslate2 wheel is already a CUDA build
        say(NVIDIA_LIBS + " The self-test below checks them.")
        settings = replace(settings, device="cuda", compute_type="float16")
    else:
        say(f"AMD needs a ROCm build of CTranslate2. Download the wheel for your system "
            f"from {CT2_RELEASES} (ROCm build, matching your Python version).")
        wheel = _ask_wheel(ask, say)
        try:
            rc = runner(["uv", "tool", "install", "--reinstall", source(), "--with", wheel])
        except FileNotFoundError:
            say(f"`uv` was not found. Install it ({UV_DOCS}) and run setup again.")
            return 1
        if rc != 0:
            say("Installing the GPU build failed.")
            return 1
        settings = replace(settings, device="cuda", compute_type="float16")
        # the install lives in uv's tool environment; test and run that binary
        try:
            bin_dir = capture(["uv", "tool", "dir", "--bin"]).strip()
        except (OSError, subprocess.CalledProcessError) as e:
            say(f"Could not find uv's tool directory (`uv tool dir --bin`: {e}).")
            return 1
        installed_bin = executable = str(Path(bin_dir) / "transcribe")

    say(f"Preferred language: one of {', '.join(LANGUAGES)}, or any ISO-639-1 code.")
    default_lang = settings.preferred_language or "en"
    lang = _choose(ask, "Preferred language", default_lang,
                   lambda a: len(a) == 2 and a.isascii() and a.isalpha() and a.islower())
    if lang != "en":
        say(f"A clip recognised as anything other than {lang} is transcribed again in English.")
    settings = replace(settings, preferred_language=lang)

    kind = "cpu" if device == "cpu" else "gpu"
    model = _choose(ask, "Model", _suggested_model(saved, keys, kind), bool)
    compute = _choose(ask, "Compute type", settings.compute_type, bool)
    settings = replace(settings, model=model, compute_type=compute,
                       clip_timeout_s=_suggested_clip_timeout(saved, kind))

    say(f"Downloading {model} ...")
    try:
        _download(model, downloader)
    except DownloadFailed as e:
        say(str(e))
        return 1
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
            if device == "nvidia":
                say(NVIDIA_LIBS)
            return 1
    say("Test transcription succeeded.")

    if service or ask("Install a systemd user unit? [y/N]: ").strip().lower() in ("y", "yes"):
        unit = Path.home() / ".config" / "systemd" / "user" / "transcribe.service"
        _write_unit(unit, _unit_text(executable), say)
        if service:
            say(f"Wrote {unit}.")
            return _start_service(runner, say)
        say(f"Wrote {unit}. Start it with: {START_HINT}")
    return 0


class DownloadFailed(Exception):
    pass


def _download(model: str, downloader: Callable[[str], Path]) -> Path:
    try:
        return downloader(model)
    except Exception as e:  # offline, unknown model id, a local path, ...
        raise DownloadFailed(f"Downloading {model} failed: {type(e).__name__}: {e}") from None


def run_download(model: str, downloader: Callable[[str], Path]) -> int:
    try:
        path = _download(model, downloader)
    except DownloadFailed as e:
        print(e)
        return 1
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
