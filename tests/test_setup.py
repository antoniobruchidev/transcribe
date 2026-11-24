from pathlib import Path

import pytest

from transcribe.config import load_settings
from transcribe.setup_cmd import run_download, run_setup

RULE = "A clip recognised as anything other than {} is transcribed again in English."


class Script:
    """Scripted answers; records prompts, fails loudly when it runs dry."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


class Rig:
    def __init__(self, *answers, test_result="ok", detect="cpu", runner_rc=0):
        self.ask = Script(*answers)
        self.said = []
        self.ran = []
        self.downloaded = []
        self.tested = []
        self.test_result = test_result
        self.detect = detect
        self.runner_rc = runner_rc

    def say(self, text):
        self.said.append(text)

    def runner(self, cmd):
        self.ran.append(cmd)
        return self.runner_rc

    def downloader(self, model):
        self.downloaded.append(model)
        return Path("/models") / model

    def tester(self, settings):
        self.tested.append(settings)
        if isinstance(self.test_result, Exception):
            raise self.test_result
        return self.test_result

    def run(self):
        return run_setup(self.ask, self.say, self.runner, self.downloader, self.tester,
                         detect_gpu=lambda: self.detect)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRANSCRIBE_CONFIG_DIR", str(tmp_path / "cfg"))
    return tmp_path / "home"


def test_cpu_setup_writes_config_no_install():
    rig = Rig("cpu", "it", "", "", "n")
    assert rig.run() == 0
    s = load_settings()
    assert (s.device, s.compute_type, s.preferred_language) == ("cpu", "int8", "it")
    assert s.model == "Systran/faster-whisper-large-v3"
    assert rig.ran == []
    assert rig.downloaded == [s.model]
    assert len(rig.tested) == 1


def test_amd_setup_installs_given_wheel(tmp_path):
    wheel = tmp_path / "ctranslate2-4.0-amd.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(wheel), "en", "", "", "n")
    assert rig.run() == 0
    assert any("https://github.com/OpenNMT/CTranslate2/releases" in t for t in rig.said)
    cmd = rig.ran[0]
    assert cmd[:4] == ["uv", "tool", "install", "--reinstall"]
    assert cmd[-2:] == ["--with", str(wheel)]
    s = load_settings()
    assert (s.device, s.compute_type) == ("cuda", "float16")


def test_checkout_install_uses_checkout_path(tmp_path):
    wheel = tmp_path / "w.whl"
    wheel.write_text("x")
    rig = Rig("nvidia", str(wheel), "en", "", "", "n")
    rig.run()
    # running from this repo: the install target is the checkout, not the name
    assert "transcribe-service" not in rig.ran[0]
    assert (Path(rig.ran[0][4]) / "pyproject.toml").exists()


def test_wheel_path_must_exist(tmp_path):
    wheel = tmp_path / "good.whl"
    wheel.write_text("x")
    rig = Rig("nvidia", str(tmp_path / "missing.whl"), str(tmp_path / "notwheel.txt"),
              str(wheel), "en", "", "", "n")
    (tmp_path / "notwheel.txt").write_text("x")
    assert rig.run() == 0
    assert len(rig.ran) == 1
    assert rig.ran[0][-1] == str(wheel)


def test_failed_install_returns_1(tmp_path):
    wheel = tmp_path / "w.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(wheel), runner_rc=2)
    assert rig.run() == 1
    assert rig.tested == []


def test_language_rule_explained():
    rig = Rig("cpu", "it", "", "", "n")
    rig.run()
    assert RULE.format("it") in rig.said


def test_english_has_no_rule_line():
    rig = Rig("cpu", "en", "", "", "n")
    rig.run()
    assert not any("transcribed again in English" in t for t in rig.said)


def test_language_must_be_iso_code():
    rig = Rig("cpu", "italian", "xx1", "ro", "", "", "n")
    rig.run()
    assert load_settings().preferred_language == "ro"


def test_device_default_is_detected_gpu():
    rig = Rig("", "n/a")  # Enter takes the default; then wheel prompt runs dry
    rig.detect = "amd"
    with pytest.raises(IndexError):
        rig.run()
    assert "[amd]" in rig.ask.prompts[0]


def test_enter_takes_detected_cpu_default():
    rig = Rig("", "en", "", "", "n")
    assert rig.run() == 0
    assert load_settings().device == "cpu"


def test_failed_test_transcription_returns_1_and_skips_unit(home):
    rig = Rig("cpu", "it", "", "", test_result=RuntimeError("no kernel image"))
    assert rig.run() == 1
    assert any("no kernel image" in t for t in rig.said)
    assert not (home / ".config/systemd/user/transcribe.service").exists()
    assert load_settings().preferred_language == "it"  # choices saved before the test


def test_unit_file_contents(home):
    rig = Rig("cpu", "en", "", "", "y")
    assert rig.run() == 0
    unit = (home / ".config/systemd/user/transcribe.service").read_text()
    assert "ExecStart=" in unit and unit.count("transcribe") >= 2
    exec_line = next(l for l in unit.splitlines() if l.startswith("ExecStart="))
    assert exec_line.endswith(" serve")
    assert Path(exec_line[len("ExecStart="):-len(" serve")]).is_absolute()
    assert "Restart=on-failure" in unit
    assert "WantedBy=default.target" in unit
    assert any("systemctl --user enable --now transcribe" in t for t in rig.said)
    assert rig.ran == []  # never runs systemctl


def test_no_unit_when_declined(home):
    rig = Rig("cpu", "en", "", "", "n")
    rig.run()
    assert not (home / ".config/systemd").exists()


def test_download_calls_downloader_with_model():
    got = []
    assert run_download("some/model", lambda m: got.append(m) or Path("/x")) == 0
    assert got == ["some/model"]
