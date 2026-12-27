"""The macOS side of setup. Nothing here runs the real launchctl."""
import os
import plistlib
import subprocess

import pytest

from test_setup import SMALL, Rig, backup_lines, home, said  # noqa: F401 (home: autouse)
from transcribe import launchd
from transcribe.config import load_settings

NAME = "io.github.antoniobruchidev.transcribe"
D = f"gui/{os.getuid()}"
T = f"{D}/{NAME}"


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
        "ProcessType": "Interactive", "ExitTimeOut": 10,
        "StandardOutPath": log, "StandardErrorPath": log,
        "EnvironmentVariables": {"HF_HOME": "/m & n"},
    }


def test_a_busy_service_is_gone_before_the_restart_gives_up(home):
    # a running decode is not interrupted: launchd kills the process after ExitTimeOut
    agent_ = plistlib.loads(launchd.plist_bytes("/t", {}))
    assert agent_["ExitTimeOut"] < launchd.BOOTSTRAP_WAIT_S


def test_no_environment_key_when_empty(home):
    assert "EnvironmentVariables" not in plistlib.loads(launchd.plist_bytes("/t", {}))


def test_setup_on_a_mac_offers_a_launch_agent(home):
    rig = mac_run()
    assert agent(home).is_file()
    assert (home / "Library/Logs").is_dir()
    assert not (home / ".config/systemd").exists()
    assert rig.ask.prompts[-1] == "Start transcribe when you log in (launchd)? [y/N]: "
    assert f'launchctl bootstrap gui/$(id -u) "{agent(home)}"' in rig.said[-1]
    # bootstrap fails on a loaded agent, so the hint says what to do then
    assert "If it is already running, use: transcribe setup --service" in rig.said[-1]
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


def test_launchd_accepts_the_agent_whatever_the_umask(home):
    # launchctl refuses a file that others can write to
    old = os.umask(0o002)
    try:
        mac_run()
        assert agent(home).stat().st_mode & 0o777 == 0o644
        agent(home).chmod(0o666)
        mac_run()
    finally:
        os.umask(old)
    assert agent(home).stat().st_mode & 0o777 == 0o644


def test_a_different_agent_is_backed_up_and_an_identical_one_is_not(home):
    agent(home).parent.mkdir(parents=True)
    agent(home).write_bytes(b"mine")
    [line] = backup_lines(mac_run())
    saved = agent(home).with_name(f"{NAME}.plist.bak")
    assert saved.read_bytes() == b"mine" and str(saved) in line
    assert backup_lines(mac_run()) == []


# -- starting it --------------------------------------------------------------

class Launchctl:
    """Stands in for `capture`: records the calls and fails as told. `failures`
    maps a subcommand to how many times it fails (-1: always)."""

    def __init__(self, missing=False, **failures):
        self.missing, self.failures = missing, failures
        self.calls, self.said, self.now = [], [], 0.0

    def capture(self, cmd):
        self.calls.append(cmd)
        if self.missing:
            raise FileNotFoundError(2, "No such file or directory", "launchctl")
        left = self.failures.get(cmd[1], 0)
        if left:
            self.failures[cmd[1]] = left - 1
            raise subprocess.CalledProcessError(5, cmd, "", f"{cmd[1].title()} failed: 125\n")
        return ""

    def sleep(self, seconds):
        self.now += seconds

    def start(self):
        return launchd.start(self.capture, self.said.append, self.sleep, lambda: self.now)

    def ran(self):
        return [c[1] for c in self.calls]


def test_start_order(home):
    ctl = Launchctl()
    assert ctl.start() == 0
    assert ctl.calls == [["launchctl", "bootout", T], ["launchctl", "enable", T],
                         ["launchctl", "bootstrap", D, str(agent(home))]]
    assert ctl.said == []


def test_nothing_loaded_yet():
    ctl = Launchctl(bootout=1)
    assert ctl.start() == 0
    assert ctl.said == [] and ctl.ran() == ["bootout", "enable", "bootstrap"]


def test_bootstrap_is_retried_while_the_old_service_stops():
    ctl = Launchctl(bootstrap=2)
    assert ctl.start() == 0
    assert ctl.now == 2
    [line] = ctl.said  # once, not at every try
    assert "up to 15 seconds" in line


def test_bootstrap_gives_up():
    ctl = Launchctl(bootstrap=-1)
    assert ctl.start() == 1
    assert ctl.now == launchd.BOOTSTRAP_WAIT_S == 15
    _waiting, line = ctl.said
    assert "The service is not running now" in line
    assert "Bootstrap failed: 125" in line and "launchctl bootstrap" in line
    assert "The config and model are saved" in line
    assert "log in on this Mac's desktop" in line


@pytest.mark.parametrize("ctl, command", [
    (Launchctl(enable=-1), "launchctl enable"),
    (Launchctl(missing=True), "launchctl bootout"),
], ids=["enable fails", "no launchctl"])
def test_enable_failure_and_missing_launchctl(ctl, command):
    assert ctl.start() == 1
    assert "bootstrap" not in ctl.ran()
    [line] = ctl.said
    assert command in line and "The config and model are saved" in line
    # only true once bootout ran
    assert ("The service is not running now" in line) == (not ctl.missing)


def test_setup_service_on_a_mac(home):
    rig = Rig("cpu", "en", "", "")  # no answer left for a service question
    assert rig.run(service=True, platform="darwin") == 0
    assert agent(home).is_file()
    assert [c[:2] for c in rig.captured] == [
        ["launchctl", "bootout"], ["launchctl", "enable"], ["launchctl", "bootstrap"]]
    assert rig.ran == []
    assert said(rig, f"transcribe is running with {SMALL}")
    assert said(rig, "It starts when you log in.")
    assert not said(rig, "loginctl") and not said(rig, "journalctl")


def test_a_service_that_does_not_answer_names_the_log():
    rig = Rig("cpu", "en", "", "")
    rig.answers = [None]
    assert rig.run(service=True, platform="darwin") == 1
    assert "~/Library/Logs/transcribe.log" in rig.said[-1]
    assert not said(rig, "journalctl") and load_settings().model == SMALL
