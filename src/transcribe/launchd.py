"""The background service on macOS: a LaunchAgent, the counterpart of the
systemd user unit. It runs while its user is logged in."""
from __future__ import annotations

import plistlib
from pathlib import Path

LABEL = "io.github.antoniobruchidev.transcribe"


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
        "StandardOutPath": str(log_path()),
        "StandardErrorPath": str(log_path()),
    }
    if environment:
        agent["EnvironmentVariables"] = environment
    return plistlib.dumps(agent)
