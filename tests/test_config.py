import json

import pytest

from transcribe.cli import main
from transcribe.config import Settings, load_settings, save_settings


def test_defaults_when_no_file(config_home):
    assert load_settings() == Settings(
        host="127.0.0.1",
        port=7390,
        model="Systran/faster-whisper-large-v3",
        device="cpu",
        compute_type="int8",
        preferred_language=None,
        fallback_language="en",
        tls_cert=None,
        tls_key=None,
        clip_timeout_s=120,
    )


def test_round_trip(config_home):
    s = Settings(
        host="0.0.0.0",
        port=9000,
        model="m",
        device="cuda",
        compute_type="float16",
        preferred_language="it",
        fallback_language="en",
        tls_cert="/c.pem",
        tls_key="/k.pem",
        clip_timeout_s=240,
    )
    save_settings(s)
    assert load_settings() == s


def test_unknown_keys_ignored(config_home):
    (config_home / "config.json").write_text(json.dumps({"port": 8000, "bogus": 1}))
    assert load_settings().port == 8000


def test_config_from_an_older_version_gets_120_seconds(config_home):
    (config_home / "config.json").write_text(json.dumps({"model": "m"}))
    assert load_settings().clip_timeout_s == 120


def test_cli_help_lists_subcommands(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for name in ("serve", "setup", "download", "token"):
        assert name in out
