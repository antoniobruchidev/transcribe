"""Interactive first-time setup and model download."""
from __future__ import annotations

import functools
import http.client
import json
import os
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Callable
from urllib.parse import unquote, urlparse

from transcribe import launchd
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
APPLE_BACK = "To go back, run setup again and choose cpu."
START_HINT = "systemctl --user enable --now transcribe"
# restart, so a service that already runs picks up the new unit and config
SERVICE_STEPS = (["daemon-reload"], ["enable", "transcribe"], ["restart", "transcribe"])
HEALTH_WAIT_S = 60
LOG_COMMAND = "journalctl --user -u transcribe"
BOOT_NOTE = 'To start it at boot before you log in: loginctl enable-linger "$USER"'
# what setup ran with and the service must see too; never a token
UNIT_ENVIRONMENT = ("TRANSCRIBE_CONFIG_DIR", "HF_HOME", "HF_HUB_CACHE")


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


def _ask_wheel(ask, say) -> str | None:
    """The wheel's path, or None when the person would rather run on the CPU."""
    while True:
        path = ask("Path to the downloaded CTranslate2 wheel (.whl), "
                   "or cpu to run on the CPU instead: ").strip()
        if path.lower() == "cpu":
            return None
        if path.endswith(".whl") and Path(path).expanduser().is_file():
            return str(Path(path).expanduser())
        say(f"{path!r} is not an existing .whl file.")


def _systemd_quoted(value: str) -> str:
    """For inside double quotes in a unit: C escapes, and `%` starts a specifier.
    `$` stays: systemd reads it literally in Environment= and in the program path."""
    for old, new in (("\\", "\\\\"), ('"', '\\"'), ("\n", "\\n"), ("%", "%%")):
        value = value.replace(old, new)
    return value


def _service_environment() -> dict[str, str]:
    found = {}
    for name in UNIT_ENVIRONMENT:
        value = os.environ.get(name)
        if not value:
            continue
        if name.startswith("HF_"):  # as huggingface_hub reads them
            value = os.path.expanduser(os.path.expandvars(value))
        found[name] = os.path.abspath(value)
    return found


def _unit_environment() -> str:
    return "".join(f'Environment="{name}={_systemd_quoted(value)}"\n'
                   for name, value in _service_environment().items())


def _unit_text(executable: str) -> str:
    return (
        "[Unit]\n"
        "Description=transcribe speech-to-text service\n"
        "After=network.target\n\n"
        "[Service]\n"
        f"{_unit_environment()}"
        f'ExecStart="{_systemd_quoted(executable)}" serve\n'
        "Restart=on-failure\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )


def _default_model(device: str) -> str:
    return CPU_MODEL if device in ("cpu", "mps") else GPU_MODEL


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


def _write_unit(unit: Path, content: bytes, say: Callable[[str], None]) -> None:
    """Write the unit, first saving a different or linked one."""
    unit.parent.mkdir(parents=True, exist_ok=True)
    link = unit.is_symlink()
    if link or (unit.exists() and unit.read_bytes() != content):
        backup = _free_backup(unit)
        if link:
            unit.rename(backup)  # keeps the link; its target is never written
        else:
            shutil.copy2(unit, backup)
        what = "was a link" if link else "differs from the new one"
        say(f"The earlier {unit.name} {what}; it is saved as {backup}.")
    unit.write_bytes(content)


def health_url(settings: Settings) -> str:
    """Where this computer reaches the service it configured."""
    host = settings.host.strip("[]")
    host = {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}.get(host, host)
    if ":" in host:
        host = f"[{host}]"
    scheme = "https" if settings.tls_cert and settings.tls_key else "http"
    return f"{scheme}://{host}:{settings.port}/healthz"


def probe_health(settings: Settings) -> dict | None:
    """The answer of /healthz, or None. The certificate is not checked: it names
    the tailnet host, not this address, and nothing secret is sent."""
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                         urllib.request.HTTPSHandler(context=context))
    try:
        with opener.open(health_url(settings), timeout=2) as response:
            answer = json.loads(response.read(65536))
    except (OSError, ValueError, http.client.HTTPException):
        return None
    return answer if isinstance(answer, dict) else None


def _check_running(settings: Settings, say: Callable[[str], None],
                   health: Callable[[Settings], dict | None],
                   sleep: Callable[[float], None], clock: Callable[[], float],
                   log_command: str, start_note: str) -> int:
    """systemctl and launchctl succeed even if `serve` exits at once, so ask the
    service itself."""
    url = health_url(settings)
    log_hint = f"See why with: {log_command}"
    deadline = clock() + HEALTH_WAIT_S
    while True:
        answer = health(settings)
        model = answer.get("model") if answer else None
        if model is not None:
            if model != settings.model:
                say(f"Another service answers at {url}, with model {model}. {log_hint}")
                return 1
            if not answer.get("ok"):
                say(f"The service failed: {answer.get('error', 'no reason given')}. {log_hint}")
                return 1
            if answer.get("loaded"):
                say(f"transcribe is running with {model} at {url}.")
                say(start_note)
                return 0
        if clock() >= deadline:
            break
        sleep(1)
    if model is not None:
        say(f"The service answers at {url}, but {model} is still loading. "
            f"Follow it with: {log_command}")
        say(start_note)
        return 0
    say(f"The service was restarted, but nothing answers at {url}. {log_hint}")
    return 1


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
    return 0


def _needs_answers(setup):
    """No input left at any question (no terminal, Ctrl-D): one line, no traceback."""
    @functools.wraps(setup)
    def run(ask, say, *args, **kwargs) -> int:
        try:
            return setup(ask, say, *args, **kwargs)
        except EOFError:
            say("\nsetup needs a terminal: there is no input to answer its questions.")
            return 1

    return run


@_needs_answers
def run_setup(ask: Callable[[str], str], say: Callable[[str], None],
              runner: Callable[[list[str]], int], downloader: Callable[[str], Path],
              tester: Callable[[Settings], str], *,
              detect_gpu: Callable[[], str] = detect_gpu,
              capture: Callable[[list[str]], str] = capture_output,
              source: Callable[[], str] = install_source,
              service: bool = False,
              health: Callable[[Settings], dict | None] = probe_health,
              sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic,
              platform: str = sys.platform,
              machine: str = os.uname().machine) -> int:
    saved = settings = load_settings()
    keys = saved_keys()
    executable = _executable()
    installed_bin: str | None = None

    devices, suggested = DEVICES, detect_gpu()
    if platform == "darwin" and machine == "arm64":
        devices += ("apple",)
        if saved.device == "mps":  # chosen earlier; never suggested by itself
            suggested = "apple"
    device = _choose(ask, f"Device ({', '.join(devices)})", suggested, lambda a: a in devices)
    wheel = None
    if device == "amd":
        say(f"AMD needs a ROCm build of CTranslate2. Download the wheel for your system "
            f"from {CT2_RELEASES} (ROCm build, matching your Python version).")
        wheel = _ask_wheel(ask, say)
        if wheel is None:
            device = "cpu"
    if device == "cpu":
        settings = replace(settings, device="cpu", compute_type="int8")
    elif device == "apple":
        say(f"The Apple GPU support in CTranslate2 is experimental. {APPLE_BACK}")
        settings = replace(settings, device="mps", compute_type="float16")
    elif device == "nvidia":
        # the standard CTranslate2 wheel is already a CUDA build
        say(NVIDIA_LIBS + " The self-test below checks them.")
        settings = replace(settings, device="cuda", compute_type="float16")
    else:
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

    # an Apple GPU is nearer to a CPU than to a graphics card: same model and clip limit
    kind = "cpu" if device in ("cpu", "apple") else "gpu"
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
            elif device == "apple":
                say(APPLE_BACK)
            return 1
    say("Test transcription succeeded.")

    mac = platform == "darwin"
    question = ("Start transcribe when you log in (launchd)?" if mac
                else "Install a systemd user unit?")
    if service or ask(f"{question} [y/N]: ").strip().lower() in ("y", "yes"):
        if mac:
            unit = launchd.plist_path()
            launchd.log_path().parent.mkdir(parents=True, exist_ok=True)
            content = launchd.plist_bytes(executable, _service_environment())
            start_hint = (f'launchctl bootstrap gui/$(id -u) "{unit}"\n'
                          "If it is already running, use: transcribe setup --service")
        else:
            unit = Path.home() / ".config" / "systemd" / "user" / "transcribe.service"
            content = _unit_text(executable).encode()
            start_hint = START_HINT
        _write_unit(unit, content, say)
        if mac:
            unit.chmod(0o644)  # launchctl refuses a file that others can write to
        if service:
            say(f"Wrote {unit}.")
            if mac:
                started = launchd.start(capture, say, sleep, clock)
                texts = (launchd.LOG_COMMAND, "It starts when you log in.")
            else:
                started = _start_service(runner, say)
                texts = (LOG_COMMAND, BOOT_NOTE)
            return started or _check_running(settings, say, health, sleep, clock, *texts)
        say(f"Wrote {unit}. Start it with: {start_hint}")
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
