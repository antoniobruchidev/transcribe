"""Per-app bearer tokens, stored as SHA-256 hashes and reloaded when the file changes."""

import hashlib
import hmac
import json
import os
import re
import secrets
from pathlib import Path

APP_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class TokenStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._stamp: tuple[int, int] | None = None
        self._hashes: dict[str, str] = {}  # app -> sha256 hex

    def _stat(self) -> tuple[int, int] | None:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _load(self) -> dict[str, str]:
        stamp = self._stat()
        if stamp != self._stamp or stamp is None:
            self._hashes = json.loads(self.path.read_text()) if stamp else {}
            self._stamp = stamp
        return self._hashes

    def _save(self, hashes: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(hashes, indent=2) + "\n")
        os.replace(tmp, self.path)
        self._stamp = None  # next read re-stats

    def add(self, app: str) -> str:
        if not APP_NAME.fullmatch(app):
            raise ValueError(f"invalid app name {app!r}: use [a-z0-9][a-z0-9_-]{{0,31}}")
        hashes = dict(self._load())
        if app in hashes:
            raise ValueError(f"app {app!r} already has a token")
        token = secrets.token_urlsafe(32)
        hashes[app] = _hash(token)
        self._save(hashes)
        return token

    def revoke(self, app: str) -> bool:
        hashes = dict(self._load())
        if app not in hashes:
            return False
        del hashes[app]
        self._save(hashes)
        return True

    def apps(self) -> list[str]:
        return sorted(self._load())

    def check(self, token: str) -> str | None:
        if not token:
            return None
        candidate = _hash(token).encode()
        found = None
        for app, digest in self._load().items():  # no early exit
            if hmac.compare_digest(candidate, digest.encode()):
                found = app
        return found
