import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from transcribe import setup_cmd
from transcribe.config import Settings, load_settings, save_settings
from transcribe.setup_cmd import install_source, run_download, run_setup, source_from_direct_url

SMALL = "Systran/faster-whisper-small"
LARGE = "Systran/faster-whisper-large-v3"
SERVICE = [["systemctl", "--user", "daemon-reload"],
           ["systemctl", "--user", "enable", "transcribe"],
           ["systemctl", "--user", "restart", "transcribe"]]
RULE = "A clip recognised as anything other than {} is transcribed again in English."


class Script:
    """Scripted answers; records prompts, fails loudly when it runs dry."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def healthz(model, loaded=True, ok=True, **extra):
    return {"ok": ok, "model": model, "loaded": loaded, **extra}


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
        self.captured = []
        self.selftest_rc = 0
        self.source = "git+https://example.invalid/transcribe@abc123"
        self.runner_raises = None
        self.fail_on = None
        self.answers = None  # /healthz answers in turn, the last repeats; None: all is well
        self.probed = []
        self.now = 0.0
        self.capture_raises = None
        self.download_raises = None

    def say(self, text):
        self.said.append(text)

    def runner(self, cmd):
        self.ran.append(cmd)
        if self.runner_raises is not None:
            raise self.runner_raises
        if cmd[-1] == "selftest":
            return self.selftest_rc
        if self.fail_on is not None:
            return 1 if self.fail_on in cmd else 0
        return self.runner_rc

    def downloader(self, model):
        self.downloaded.append(model)
        if self.download_raises is not None:
            raise self.download_raises
        return Path("/models") / model

    def tester(self, settings):
        self.tested.append(settings)
        if isinstance(self.test_result, Exception):
            raise self.test_result
        return self.test_result

    def run(self, **kw):
        return run_setup(self.ask, self.say, self.runner, self.downloader, self.tester,
                         detect_gpu=lambda: self.detect, capture=self.capture,
                         source=lambda: self.source, health=self.health,
                         sleep=self.sleep, clock=lambda: self.now,
                         platform=kw.pop("platform", "linux"),
                         machine=kw.pop("machine", "x86_64"), **kw)

    def health(self, settings):
        self.probed.append(settings)
        if self.answers is None:
            return healthz(settings.model)
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]

    def sleep(self, seconds):
        self.now += seconds

    def capture(self, cmd):
        self.captured.append(cmd)
        if self.capture_raises is not None:
            raise self.capture_raises
        return "/uvbin\n"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TRANSCRIBE_CONFIG_DIR", str(tmp_path / "cfg"))
    return tmp_path / "home"


def test_cpu_setup_writes_config_no_install():
    rig = Rig("cpu", "it", "", "", "n")
    assert rig.run() == 0
    s = load_settings()
    assert (s.device, s.compute_type, s.preferred_language) == ("cpu", "int8", "it")
    assert s.model == SMALL
    assert s.clip_timeout_s == 240
    assert rig.ran == []
    assert rig.downloaded == [s.model]
    assert len(rig.tested) == 1


def test_amd_setup_installs_given_wheel(tmp_path):
    wheel = tmp_path / "ctranslate2-4.0-amd.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(wheel), "en", "", "", "n")
    assert rig.run() == 0
    assert any("https://github.com/OpenNMT/CTranslate2/releases" in t for t in rig.said)
    assert rig.ran[0] == ["uv", "tool", "install", "--reinstall", rig.source,
                          "--with", str(wheel)]
    assert rig.captured == [["uv", "tool", "dir", "--bin"]]
    assert rig.ran[1] == ["/uvbin/transcribe", "selftest"]
    assert rig.tested == []  # GPU build is tested in its own environment
    s = load_settings()
    assert (s.device, s.compute_type) == ("cuda", "float16")


def test_nvidia_needs_no_wheel_and_names_the_cuda_libraries():
    rig = Rig("nvidia", "en", "", "", "n")
    assert rig.run() == 0
    assert rig.ran == [] and rig.captured == []  # the default install is a CUDA build
    assert not any("wheel" in p for p in rig.ask.prompts)
    assert any("cuBLAS" in t and "cuDNN 9" in t and "CUDA 12" in t for t in rig.said)
    assert [(t.device, t.compute_type) for t in rig.tested] == [("cuda", "float16")]
    s = load_settings()
    assert (s.device, s.compute_type) == ("cuda", "float16")


def test_nvidia_failed_selftest_names_the_missing_libraries(home):
    rig = Rig("nvidia", "en", "", "", test_result=RuntimeError("libcublas.so.12: not found"))
    assert rig.run() == 1
    after = rig.said[rig.said.index("Test transcription failed: libcublas.so.12: not found"):]
    assert any("cuBLAS" in t and "cuDNN 9" in t for t in after)
    assert not (home / ".config/systemd/user/transcribe.service").exists()


@pytest.mark.parametrize("direct_url, expected", [
    (None, "transcribe-service"),
    ({"url": "https://github.com/someone/transcribe",
      "vcs_info": {"vcs": "git", "commit_id": "0123abc", "requested_revision": "main"}},
     "git+https://github.com/someone/transcribe@0123abc"),
    ({"url": "file:///home/me/src/transcribe", "dir_info": {}}, "/home/me/src/transcribe"),
    ({"url": "file:///home/me/my%20src/transcribe", "dir_info": {"editable": True}},
     "/home/me/my src/transcribe"),
    ({"url": "file:///tmp/transcribe_service-0.1.0-py3-none-any.whl",
      "archive_info": {}}, "/tmp/transcribe_service-0.1.0-py3-none-any.whl"),
])
def test_reinstall_source_from_direct_url(direct_url, expected):
    text = None if direct_url is None else json.dumps(direct_url)
    assert source_from_direct_url(text) == expected


def test_dev_install_reinstalls_from_this_checkout():
    assert (Path(install_source()) / "pyproject.toml").is_file()


def test_wheel_path_must_exist(tmp_path):
    wheel = tmp_path / "good.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(tmp_path / "missing.whl"), str(tmp_path / "notwheel.txt"),
              str(wheel), "en", "", "", "n")
    (tmp_path / "notwheel.txt").write_text("x")
    assert rig.run() == 0
    assert len([c for c in rig.ran if c[:3] == ["uv", "tool", "install"]]) == 1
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
    assert exec_line.startswith('ExecStart="') and exec_line.endswith('" serve')
    assert Path(exec_line[len('ExecStart="'):-len('" serve')]).is_absolute()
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


def test_gpu_unit_names_tested_binary(home, tmp_path):
    wheel = tmp_path / "w.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(wheel), "en", "", "", "y")
    assert rig.run() == 0
    unit = (home / ".config/systemd/user/transcribe.service").read_text()
    assert 'ExecStart="/uvbin/transcribe" serve\n' in unit


def test_failing_gpu_selftest_returns_1_no_unit(home, tmp_path):
    wheel = tmp_path / "w.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(wheel), "en", "", "")
    rig.selftest_rc = 1
    assert rig.run() == 1
    assert not (home / ".config/systemd/user/transcribe.service").exists()


def test_real_tester_decodes_with_vad_off(monkeypatch):
    import faster_whisper

    from transcribe.setup_cmd import real_tester

    calls = {}

    class Stub:
        def __init__(self, model, device, compute_type):
            calls["init"] = (model, device, compute_type)

        def transcribe(self, audio, **kw):
            calls["kw"] = kw
            calls["len"] = len(audio)
            return iter([]), None

    monkeypatch.setattr(faster_whisper, "WhisperModel", Stub)
    real_tester(Settings(device="cuda", compute_type="float16"))
    assert calls["kw"]["vad_filter"] is False
    assert calls["len"] == 16000
    assert calls["init"][1:] == ("cuda", "float16")


def test_selftest_subcommand_exit_codes(config_home, monkeypatch, capsys):
    from transcribe import setup_cmd
    from transcribe.cli import main

    monkeypatch.setattr(setup_cmd, "real_tester", lambda s: "")
    assert main(["selftest"]) == 0
    assert capsys.readouterr().out.strip() == "OK"

    def boom(s):
        raise RuntimeError("no kernel image")

    monkeypatch.setattr(setup_cmd, "real_tester", boom)
    assert main(["selftest"]) == 1
    assert "no kernel image" in capsys.readouterr().out


def test_missing_uv_is_a_clear_error(tmp_path):
    wheel = tmp_path / "w.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(wheel))
    rig.runner_raises = FileNotFoundError(2, "No such file or directory", "uv")
    assert rig.run() == 1
    assert any("`uv` was not found" in t for t in rig.said)


@pytest.mark.parametrize("error", [
    subprocess.CalledProcessError(2, ["uv", "tool", "dir", "--bin"]),
    FileNotFoundError(2, "No such file or directory", "uv"),
])
def test_uv_tool_dir_failure_is_a_clear_error(tmp_path, error):
    wheel = tmp_path / "w.whl"
    wheel.write_text("x")
    rig = Rig("amd", str(wheel))
    rig.capture_raises = error
    assert rig.run() == 1
    assert any("uv tool dir --bin" in t for t in rig.said)
    assert not any(c[-1] == "selftest" for c in rig.ran)


def test_failed_download_is_a_clear_error_and_saves_nothing(config_home):
    rig = Rig("cpu", "it", "", "")
    rig.download_raises = OSError("offline")
    assert rig.run() == 1
    assert f"Downloading {SMALL} failed: OSError: offline" in rig.said
    assert rig.tested == []
    assert not (config_home / "config.json").exists()


def test_download_command_failure_returns_1(capsys):
    def boom(model):
        raise ValueError("Repo id must be in the form 'repo_name'")

    assert run_download("/not/a/repo", boom) == 1
    assert "Downloading /not/a/repo failed: ValueError: Repo id" in capsys.readouterr().out


def run_once(device, model="", **rig_kw):
    """One setup run taking every default except the device (and the model, if given)."""
    wheel = []
    if device == "amd":
        path = Path(load_settings_dir()) / "w.whl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
        wheel = [str(path)]
    rig = Rig(device, *wheel, "en", model, "", "n", **rig_kw)
    assert rig.run() == 0
    return rig


def load_settings_dir():
    from transcribe.config import config_dir

    return config_dir()


@pytest.mark.parametrize("device", ["nvidia", "amd"])
def test_gpu_suggests_large_and_120_seconds(device):
    run_once(device)
    s = load_settings()
    assert (s.model, s.clip_timeout_s) == (LARGE, 120)


@pytest.mark.parametrize("device", ["cpu", "nvidia"])
def test_a_chosen_model_stays_the_suggestion(device):
    run_once(device, "Systran/faster-whisper-medium")
    again = run_once(device)
    assert again.downloaded == ["Systran/faster-whisper-medium"]


@pytest.mark.parametrize("device, model", [("cpu", LARGE), ("nvidia", SMALL)])
def test_the_other_devices_default_typed_by_hand_stays(device, model):
    run_once(device, model)
    assert run_once(device).downloaded == [model]


@pytest.mark.parametrize("first, second, expected", [
    ("cpu", "nvidia", LARGE), ("nvidia", "cpu", SMALL),
])
def test_an_accepted_default_follows_the_device(first, second, expected):
    run_once(first)
    assert run_once(second).downloaded == [expected]


@pytest.mark.parametrize("saved_device", ["cpu", "cuda"])
def test_large_saved_by_an_older_version_is_not_a_choice_on_cpu(saved_device):
    # before clip_timeout_s existed, large-v3 was suggested on every device
    d = load_settings_dir()
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model": LARGE, "device": saved_device}))
    assert run_once("cpu").downloaded == [SMALL]


def test_small_saved_by_an_older_version_was_chosen():
    d = load_settings_dir()
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"model": SMALL, "device": "cpu"}))
    assert run_once("nvidia").downloaded == [SMALL]


def test_a_hand_set_clip_timeout_is_kept():
    save_settings(Settings(clip_timeout_s=200))
    run_once("cpu")
    assert load_settings().clip_timeout_s == 200


@pytest.mark.parametrize("bad", [0, -1, "240", None, True])
def test_setup_replaces_an_unusable_clip_timeout(bad):
    d = load_settings_dir()
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"clip_timeout_s": bad}))
    run_once("cpu")
    assert load_settings().clip_timeout_s == 240


def test_service_writes_and_enables_the_unit_without_asking(home):
    rig = Rig("cpu", "en", "", "")  # no answer left for a unit question
    assert rig.run(service=True) == 0
    assert (home / ".config/systemd/user/transcribe.service").exists()
    assert rig.ran == SERVICE
    assert not any("unit" in p for p in rig.ask.prompts)
    assert len([t for t in rig.said if "loginctl enable-linger" in t]) == 1


@pytest.mark.parametrize("step", [0, 1, 2], ids=["daemon-reload", "enable", "restart"])
def test_service_reports_a_systemctl_failure_after_saving(step):
    rig = Rig("cpu", "en", "", "")
    rig.fail_on = SERVICE[step][2]
    assert rig.run(service=True) == 1
    assert rig.ran == SERVICE[:step + 1]  # stops at the first failure
    assert load_settings().model == SMALL and rig.downloaded == [SMALL]
    line = rig.said[-1]
    assert f"`{' '.join(SERVICE[step])}` failed" in line and "saved" in line
    assert "run setup again from a normal login on this computer" in line
    assert not any("enable-linger" in t for t in rig.said)


def test_service_without_systemctl_is_a_clear_error():
    rig = Rig("cpu", "en", "", "")
    rig.runner_raises = FileNotFoundError(2, "No such file or directory", "systemctl")
    assert rig.run(service=True) == 1
    assert "`systemctl --user daemon-reload` failed" in rig.said[-1]
    assert load_settings().model == SMALL


def unit_dir(home):
    d = home / ".config/systemd/user"
    d.mkdir(parents=True, exist_ok=True)
    return d


def service_run(service=True):
    answers = ("cpu", "en", "", "") if service else ("cpu", "en", "", "", "y")
    rig = Rig(*answers)
    assert rig.run(service=service) == 0
    return rig


def backup_lines(rig):
    return [t for t in rig.said if ".bak" in t]


MINE = "[Service]\nExecStart=/opt/transcribe serve --host 0.0.0.0\nEnvironment=A=b\n"


@pytest.mark.parametrize("service", [True, False])
def test_an_edited_unit_is_backed_up_before_it_is_replaced(home, service):
    d = unit_dir(home)
    (d / "transcribe.service").write_text(MINE)
    rig = service_run(service)
    assert (d / "transcribe.service.bak").read_text() == MINE
    assert "Description=transcribe" in (d / "transcribe.service").read_text()
    assert len(backup_lines(rig)) == 1
    assert str(d / "transcribe.service.bak") in backup_lines(rig)[0]
    assert "differs from the new one" in backup_lines(rig)[0]


def test_an_identical_unit_gets_no_backup(home):
    service_run()
    rig = service_run()
    assert sorted(p.name for p in unit_dir(home).iterdir()) == ["transcribe.service"]
    assert backup_lines(rig) == []


def test_a_backup_is_never_overwritten(home):
    d = unit_dir(home)
    (d / "transcribe.service.bak").write_text("first")
    (d / "transcribe.service.bak.1").symlink_to(d / "gone")  # dangling, still taken
    (d / "transcribe.service").write_text(MINE)
    rig = service_run()
    assert (d / "transcribe.service.bak").read_text() == "first"
    assert (d / "transcribe.service.bak.1").is_symlink()
    assert (d / "transcribe.service.bak.2").read_text() == MINE
    assert str(d / "transcribe.service.bak.2") in backup_lines(rig)[0]


@pytest.mark.parametrize("target_text", ["identical", MINE, None], ids=["same", "edited", "dangling"])
def test_a_symlinked_unit_is_saved_and_never_written_through(home, tmp_path, target_text):
    d = unit_dir(home)
    unit = d / "transcribe.service"
    target = tmp_path / "my.service"
    if target_text == "identical":
        service_run()
        target_text = unit.read_text()
        unit.unlink()
    if target_text is not None:
        target.write_text(target_text)
    unit.symlink_to(target)
    rig = service_run()
    saved = d / "transcribe.service.bak"
    assert saved.is_symlink() and saved.readlink() == target
    assert not unit.is_symlink() and "Description=transcribe" in unit.read_text()
    assert (target.read_text() if target.exists() else None) == target_text
    assert len(backup_lines(rig)) == 1
    assert "was a link" in backup_lines(rig)[0]


def test_a_unit_from_0_1_0_is_said_to_differ(home):
    d = unit_dir(home)
    (d / "transcribe.service").write_text(
        "[Unit]\nDescription=transcribe speech-to-text service\nAfter=network.target\n\n"
        "[Service]\nExecStart=/home/me/.local/bin/transcribe serve\nRestart=on-failure\n\n"
        "[Install]\nWantedBy=default.target\n")
    [line] = backup_lines(service_run())
    assert "differs from the new one" in line and "changes of its own" not in line


def executable(path, mode=0o755):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(mode)
    return path


@pytest.mark.parametrize("name, mode, running_wins", [
    ("transcribe", 0o755, True),
    ("transcribe", 0o644, False),
    ("pytest", 0o755, False),
])
def test_the_unit_runs_the_running_program_before_path(tmp_path, monkeypatch, name, mode,
                                                       running_wins):
    running = executable(tmp_path / "venv" / name, mode)
    link = tmp_path / "link" / name
    link.parent.mkdir()
    link.symlink_to(running)
    on_path = executable(tmp_path / "path" / "transcribe")
    monkeypatch.setenv("PATH", str(on_path.parent))
    monkeypatch.setattr("sys.argv", [str(link), "setup"])
    assert setup_cmd._executable() == str(running if running_wins else on_path)


def test_service_is_not_enabled_after_a_failed_selftest(home):
    rig = Rig("cpu", "en", "", "", test_result=RuntimeError("boom"))
    assert rig.run(service=True) == 1
    assert rig.ran == []
    assert not (home / ".config/systemd/user/transcribe.service").exists()


@pytest.mark.parametrize("argv, expected", [(["setup"], False), (["setup", "--service"], True)])
def test_cli_passes_the_service_flag(monkeypatch, argv, expected):
    from transcribe import setup_cmd
    from transcribe.cli import main

    seen = []
    monkeypatch.setattr(setup_cmd, "run_setup", lambda *a, **kw: seen.append(kw["service"]) or 0)
    assert main(argv) == 0
    assert seen == [expected]


# -- no terminal -------------------------------------------------------------

def run_out(*answers):
    """input() with only these answers, then end of file."""
    left = list(answers)

    def ask(prompt):
        if not left:
            raise EOFError
        return left.pop(0)

    return ask


@pytest.mark.parametrize("answers", [(), ("cpu",), ("cpu", "en"), ("cpu", "en", ""), ("amd",)],
                         ids=["device", "language", "model", "compute", "wheel"])
def test_no_input_left_is_one_line_and_writes_nothing(home, config_home, answers):
    rig = Rig()
    rig.ask = run_out(*answers)
    assert rig.run(service=True) == 1
    assert "needs a terminal" in rig.said[-1]
    assert rig.downloaded == [] and rig.ran == []
    assert not (config_home / "config.json").exists()
    assert not (home / ".config/systemd").exists()


def test_no_input_at_the_unit_question_writes_no_unit(home):
    rig = Rig()
    rig.ask = run_out("cpu", "en", "", "")
    assert rig.run() == 1
    assert "needs a terminal" in rig.said[-1]
    assert not (home / ".config/systemd").exists()


def test_setup_with_stdin_closed_has_no_traceback(home, config_home):
    done = subprocess.run(
        [sys.executable, "-c", "from transcribe.cli import main; "
         "raise SystemExit(main(['setup', '--service']))"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert "needs a terminal" in done.stdout
    assert "Traceback" not in done.stderr and "EOFError" not in done.stderr
    assert not (config_home / "config.json").exists()


# -- is the service really running? ------------------------------------------

def service_rig(answers):
    rig = Rig("cpu", "en", "", "")
    rig.answers = answers
    return rig


def said(rig, text):
    return [t for t in rig.said if text in t]


def test_running_is_said_only_after_healthz_answers_with_the_model():
    rig = service_rig([None, None, healthz(SMALL, loaded=False), healthz(SMALL)])
    assert rig.run(service=True) == 0
    assert len(rig.probed) == 4
    assert rig.probed[0].model == SMALL
    assert len(said(rig, f"transcribe is running with {SMALL}")) == 1
    assert len(said(rig, "loginctl enable-linger")) == 1


def test_a_model_still_loading_at_the_end_is_said_so():
    rig = service_rig([healthz(SMALL, loaded=False)])
    assert rig.run(service=True) == 0
    assert said(rig, "still loading") and not said(rig, "is running")
    assert rig.now == setup_cmd.HEALTH_WAIT_S


@pytest.mark.parametrize("answers", [
    [None],
    [{"status": "some other program"}],
    [healthz(LARGE)],
    [healthz(SMALL, loaded=False, ok=False, error="no such device")],
    [healthz(SMALL, loaded=False), None],
], ids=["nothing", "not transcribe", "another model", "load failed", "died while loading"])
def test_a_service_that_does_not_serve_is_an_error(answers):
    rig = service_rig(answers)
    assert rig.run(service=True) == 1
    assert "journalctl --user -u transcribe" in rig.said[-1]
    assert not said(rig, "is running") and not said(rig, "enable-linger")
    assert load_settings().model == SMALL


@pytest.mark.parametrize("settings, url", [
    (dict(), "http://127.0.0.1:7390/healthz"),
    (dict(port=9000, host="0.0.0.0", tls_cert="c", tls_key="k"), "https://127.0.0.1:9000/healthz"),
    (dict(host="::"), "http://[::1]:7390/healthz"),
    (dict(host="[::1]"), "http://[::1]:7390/healthz"),
    (dict(host="192.168.1.20", tls_cert="c", tls_key="k"), "https://192.168.1.20:7390/healthz"),
])
def test_health_url(settings, url):
    assert setup_cmd.health_url(Settings(**settings)) == url


def stub_server(body, tls=None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/healthz" else 404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # any free port
    if tls:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(*tls)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("body, expected", [
    (b'{"ok": true, "model": "m", "loaded": true}', {"ok": True, "model": "m", "loaded": True}),
    (b"<html>", None),
    (b"[1]", None),
])
def test_probe_reads_healthz_and_ignores_proxies(monkeypatch, body, expected):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    server = stub_server(body)
    try:
        assert setup_cmd.probe_health(Settings(port=server.server_port)) == expected
    finally:
        server.shutdown()
        server.server_close()
    assert setup_cmd.probe_health(Settings(port=server.server_port)) is None  # nothing there


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl for a certificate")
def test_probe_uses_https_with_a_certificate_for_another_name(tmp_path):
    cert, key = str(tmp_path / "c.pem"), str(tmp_path / "k.pem")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
                    "-subj", "/CN=my-box.example.ts.net", "-keyout", key, "-out", cert],
                   check=True, capture_output=True)
    server = stub_server(b'{"ok": true}', tls=(cert, key))
    try:
        settings = Settings(port=server.server_port, tls_cert=cert, tls_key=key)
        assert setup_cmd.probe_health(settings) == {"ok": True}
    finally:
        server.shutdown()
        server.server_close()


# -- the unit ------------------------------------------------------------------

def unit_text(home):
    return (home / ".config/systemd/user/transcribe.service").read_text()


def environment_lines(home):
    return [l for l in unit_text(home).splitlines() if l.startswith("Environment=")]


def test_unit_keeps_the_directories_setup_used(home, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRANSCRIBE_CONFIG_DIR", 'my cfg 100% "a"\\b $X')
    monkeypatch.setenv("HF_HOME", "~/hf")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_secret2")
    service_run()
    cfg = str(tmp_path) + '/my cfg 100%% \\"a\\"\\\\b $X'
    assert environment_lines(home) == [
        f'Environment="TRANSCRIBE_CONFIG_DIR={cfg}"',
        f'Environment="HF_HOME={home}/hf"',
        f'Environment="HF_HUB_CACHE={tmp_path}/cache"',
    ]
    assert "hf_secret" not in unit_text(home) and "TOKEN" not in unit_text(home)


def test_unit_has_no_environment_when_nothing_is_set(home, monkeypatch):
    monkeypatch.delenv("TRANSCRIBE_CONFIG_DIR")
    monkeypatch.setenv("HF_HOME", "")
    service_run()
    assert environment_lines(home) == []


def test_unit_quotes_the_program_path():
    text = setup_cmd._unit_text('/a b/100%/$HOME/transcribe')
    # systemd takes `$` in the program path literally: `$$` would name another file
    assert 'ExecStart="/a b/100%%/$HOME/transcribe" serve\n' in text


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="needs systemd-analyze")
def test_systemd_accepts_a_program_path_with_spaces_and_signs(tmp_path):
    program = executable(tmp_path / "a b 100% $HOME ${X};#" / "transcribe")
    units = tmp_path / "units"
    units.mkdir()
    (units / "quoted.service").write_text(setup_cmd._unit_text(str(program)))
    done = subprocess.run(["systemd-analyze", "--user", "verify", str(units / "quoted.service")],
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "SYSTEMD_UNIT_PATH": f"{units}:"})
    assert "quoted.service" not in done.stderr, done.stderr


# -- getting out of the wheel question -------------------------------------------

@pytest.mark.parametrize("reply", ["cpu", " CPU "])
def test_cpu_at_the_wheel_question_continues_as_a_cpu_setup(reply):
    rig = Rig("", reply, "en", "", "", "n")
    rig.detect = "amd"
    assert rig.run() == 0
    assert "cpu" in rig.ask.prompts[1] and ".whl" in rig.ask.prompts[1]
    assert rig.ran == [] and len(rig.tested) == 1
    s = load_settings()
    assert (s.device, s.compute_type, s.model, s.clip_timeout_s) == ("cpu", "int8", SMALL, 240)


# -- the Apple GPU ------------------------------------------------------------

TURBO = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
MAC = {"platform": "darwin", "machine": "arm64"}


def mac_setup(device="", model=""):
    rig = Rig(device, "en", model, "", "n")
    assert rig.run(**MAC) == 0
    return rig


def test_apple_silicon_offers_its_gpu_but_suggests_the_cpu():
    rig = mac_setup()
    assert rig.ask.prompts[0] == "Device (cpu, nvidia, amd, apple) [cpu]: "
    assert load_settings().device == "cpu"
    assert not said(rig, "experimental")


@pytest.mark.parametrize("platform, machine", [
    ("linux", "x86_64"), ("linux", "arm64"), ("linux", "aarch64"), ("darwin", "x86_64"),
])
def test_no_apple_gpu_elsewhere(platform, machine):
    rig = Rig("apple", "cpu", "en", "", "", "n")
    assert rig.run(platform=platform, machine=machine) == 0
    assert rig.ask.prompts[:2] == ["Device (cpu, nvidia, amd) [cpu]: "] * 2
    assert load_settings().device == "cpu"


def test_apple_setup():
    rig = mac_setup("apple")
    s = load_settings()
    assert (s.device, s.compute_type, s.model, s.clip_timeout_s) == ("mps", "float16", SMALL, 240)
    assert rig.ran == [] and rig.tested == [s]
    [line] = [t for t in rig.said if "experimental" in t]
    assert "run setup again and choose cpu" in line


@pytest.mark.parametrize("model", ["", TURBO, LARGE])
@pytest.mark.parametrize("device, saved", [("apple", "mps"), ("cpu", "cpu")])
def test_enter_through_a_second_mac_setup_changes_nothing(device, saved, model):
    mac_setup(device, model)
    before = load_settings()
    again = mac_setup()
    assert again.ask.prompts[0].endswith(f"[{device}]: ")
    assert load_settings() == before
    assert (before.device, before.model) == (saved, model or SMALL)


@pytest.mark.parametrize("first, second", [("cpu", "apple"), ("apple", "cpu")])
@pytest.mark.parametrize("model", ["", TURBO])
def test_the_model_stays_when_a_mac_changes_device(first, second, model):
    mac_setup(first, model)
    mac_setup(second)
    assert load_settings().model == (model or SMALL)


def test_a_default_of_the_apple_gpu_is_not_a_choice_elsewhere():
    mac_setup("apple")  # then the config moves to a computer with an NVIDIA card
    assert run_once("nvidia").downloaded == [LARGE]


def test_a_saved_apple_gpu_is_not_suggested_where_it_cannot_run():
    save_settings(Settings(device="mps", compute_type="float16", model=SMALL))
    rig = Rig("", "en", "", "", "n")
    assert rig.run() == 0
    assert rig.ask.prompts[0] == "Device (cpu, nvidia, amd) [cpu]: "
    assert (load_settings().device, load_settings().compute_type) == ("cpu", "int8")


def test_a_failed_apple_self_test_says_how_to_go_back():
    rig = Rig("apple", "en", "", "", test_result=IndexError("vector"))
    assert rig.run(**MAC) == 1
    assert "Test transcription failed: vector" in rig.said[-2]
    assert "run setup again and choose cpu" in rig.said[-1]


def test_a_failed_cpu_self_test_on_a_mac_has_no_gpu_advice():
    rig = Rig("cpu", "en", "", "", test_result=RuntimeError("bad"))
    assert rig.run(**MAC) == 1
    assert not said(rig, "choose cpu")


def test_the_service_starts_with_the_apple_gpu():
    rig = Rig("apple", "en", "", "")
    assert rig.run(service=True, **MAC) == 0
    assert [c[1] for c in rig.captured] == ["bootout", "enable", "bootstrap"]
    assert said(rig, f"transcribe is running with {SMALL}")
