import pytest


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIBE_CONFIG_DIR", str(tmp_path))
    return tmp_path
