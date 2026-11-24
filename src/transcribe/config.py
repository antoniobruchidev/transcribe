"""Settings stored as JSON under the config directory."""

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def config_dir() -> Path:
    override = os.environ.get("TRANSCRIBE_CONFIG_DIR")
    if override:
        return Path(override)
    return Path.home() / ".config" / "transcribe"


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 7390
    model: str = "Systran/faster-whisper-large-v3"
    device: str = "cpu"
    compute_type: str = "int8"
    preferred_language: str | None = None
    fallback_language: str = "en"
    tls_cert: str | None = None
    tls_key: str | None = None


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
