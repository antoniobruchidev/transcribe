"""The background service on macOS: a LaunchAgent, the counterpart of the
systemd user unit. It runs while its user is logged in."""
from __future__ import annotations

import os
import plistlib
import subprocess
from pathlib import Path
from typing import Callable

LABEL = "io.github.antoniobruchidev.transcribe"
BOOTSTRAP_WAIT_S = 15  # for the old service to be gone after bootout
LOG_COMMAND = "tail -n 50 ~/Library/Logs/transcribe.log"


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def log_path() -> Path:
    return Path.home() / "Library" / "Logs" / "transcribe.log"


def plist_bytes(executable: str, environment: dict[str, str]) -> bytes:
    agent = {
        "Label": LABEL,
        "ProgramArguments": [executable, "serve"],
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},  # as Restart=on-failure
        "ProcessType": "Interactive",  # else macOS throttles live transcription
        # a clip being transcribed holds up the exit; below BOOTSTRAP_WAIT_S
        "ExitTimeOut": 10,
        "StandardOutPath": str(log_path()),
        "StandardErrorPath": str(log_path()),
    }
    if environment:
        agent["EnvironmentVariables"] = environment
    return plistlib.dumps(agent)


def start(capture: Callable[[list[str]], str], say: Callable[[str], None],
          sleep: Callable[[float], None], clock: Callable[[], float]) -> int:
    """(Re)start the agent from its file. The calls are captured, so the
    failures expected here print nothing."""
    domain = f"gui/{os.getuid()}"
    target = f"{domain}/{LABEL}"

    def launchctl(*args: str) -> str | None:
        """What went wrong, or None. OSError (no launchctl) is the caller's."""
        try:
            capture(["launchctl", *args])
        except subprocess.CalledProcessError as e:
            return " ".join((e.stderr or "").split()) or f"exit {e.returncode}"
        return None

    def give_up(command: str, reason: object, stopped: str = "") -> int:
        say(f"`launchctl {command}` failed: {reason}. {stopped}The config and model are saved. "
            "If nobody is logged in on the desktop, log in on this Mac's desktop and run setup "
            "again.")
        return 1

    try:
        launchctl("bootout", target)  # fails when nothing is loaded: fine
    except OSError as e:
        return give_up(f"bootout {target}", e)
    stopped = "The service is not running now. "
    if failure := launchctl("enable", target):
        return give_up(f"enable {target}", failure, stopped)
    # bootout can return before the old service is gone; until then this fails
    deadline = clock() + BOOTSTRAP_WAIT_S
    waiting = False
    while failure := launchctl("bootstrap", domain, str(plist_path())):
        if clock() >= deadline:
            return give_up(f"bootstrap {domain} {plist_path()}", failure, stopped)
        if not waiting:
            say(f"Waiting up to {BOOTSTRAP_WAIT_S} seconds for launchd to start the service ...")
            waiting = True
        sleep(1)
    return 0
