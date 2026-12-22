"""The macOS side of setup. Nothing here runs the real launchctl."""
import plistlib

import pytest

from test_setup import Rig, backup_lines, home  # noqa: F401 (home is an autouse fixture)
from transcribe import launchd

NAME = "io.github.antoniobruchidev.transcribe"


def agent(home):
    return home / f"Library/LaunchAgents/{NAME}.plist"


def mac_run():
    rig = Rig("cpu", "en", "", "", "y")
    assert rig.run(platform="darwin") == 0
    return rig


def test_plist_keys(home):
    p = plistlib.loads(launchd.plist_bytes("/a b/R&D <x>/transcribe", {"HF_HOME": "/m & n"}))
    log = str(home / "Library/Logs/transcribe.log")
    assert p == {
        "Label": NAME,
        "ProgramArguments": ["/a b/R&D <x>/transcribe", "serve"],
        "RunAtLoad": True, "KeepAlive": {"SuccessfulExit": False},
        "ProcessType": "Interactive",
        "StandardOutPath": log, "StandardErrorPath": log,
        "EnvironmentVariables": {"HF_HOME": "/m & n"},
    }


def test_no_environment_key_when_empty(home):
    assert "EnvironmentVariables" not in plistlib.loads(launchd.plist_bytes("/t", {}))


def test_setup_on_a_mac_offers_a_launch_agent(home):
    rig = mac_run()
    assert agent(home).is_file()
    assert (home / "Library/Logs").is_dir()
    assert not (home / ".config/systemd").exists()
    assert rig.ask.prompts[-1] == "Start transcribe when you log in (launchd)? [y/N]: "
    assert f'launchctl bootstrap gui/$(id -u) "{agent(home)}"' in rig.said[-1]
    assert rig.ran == []


def test_the_agent_keeps_the_folders_and_no_token(home, tmp_path, monkeypatch):
    monkeypatch.setenv("TRANSCRIBE_CONFIG_DIR", str(tmp_path / 'my cfg 100% "a"'))
    monkeypatch.setenv("HF_HOME", "~/hf")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    mac_run()
    raw = agent(home).read_bytes()
    assert plistlib.loads(raw)["EnvironmentVariables"] == {
        "TRANSCRIBE_CONFIG_DIR": str(tmp_path / 'my cfg 100% "a"'), "HF_HOME": f"{home}/hf"}
    assert b"hf_secret" not in raw and b"TOKEN" not in raw


def test_a_different_agent_is_backed_up_and_an_identical_one_is_not(home):
    agent(home).parent.mkdir(parents=True)
    agent(home).write_bytes(b"mine")
    [line] = backup_lines(mac_run())
    saved = agent(home).with_name(f"{NAME}.plist.bak")
    assert saved.read_bytes() == b"mine" and str(saved) in line
    assert backup_lines(mac_run()) == []
