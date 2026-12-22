"""Settings stored as JSON under the config directory."""

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def config_dir() -> Path:
    override = os.environ.get("TRANSCRIBE_CONFIG_DIR")
    if override:
        return Path(override)
    return Path.home() / ".config" / "transcribe"


CPU_MODEL = "Systran/faster-whisper-small"
GPU_MODEL = "Systran/faster-whisper-large-v3"
# how long a clip may take, queue wait included, before the answer is 504
CPU_CLIP_TIMEOUT_S = 240
GPU_CLIP_TIMEOUT_S = 120


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 7390
    model: str = GPU_MODEL
    device: str = "cpu"
    compute_type: str = "int8"
    preferred_language: str | None = None
    fallback_language: str = "en"
    tls_cert: str | None = None
    tls_key: str | None = None
    clip_timeout_s: float = GPU_CLIP_TIMEOUT_S


def valid_clip_timeout(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def saved_keys() -> set[str]:
    """The settings the config file itself names (none without a file)."""
    path = config_dir() / "config.json"
    return set(json.loads(path.read_text())) if path.exists() else set()


def load_settings() -> Settings:
    path = config_dir() / "config.json"
    if not path.exists():
        return Settings()
    data = json.loads(path.read_text())
    known = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in data.items() if k in known})


def save_settings(s: Settings) -> None:
    d = config_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(asdict(s), indent=2) + "\n")
