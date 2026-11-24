import pytest

from transcribe.cli import main
from transcribe.tokens import TokenStore


@pytest.fixture
def store(tmp_path):
    return TokenStore(tmp_path / "tokens.json")


def test_add_then_check_returns_app(store):
    tok = store.add("notes")
    assert store.check(tok) == "notes"
    assert store.apps() == ["notes"]


def test_file_holds_only_hashes_and_is_0600(store):
    tok = store.add("notes")
    assert tok not in store.path.read_text()
    assert store.path.stat().st_mode & 0o777 == 0o600


def test_wrong_token_is_none(store):
    store.add("notes")
    assert store.check("nope") is None


def test_empty_token_is_none(store):
    store.add("notes")
    assert store.check("") is None


def test_revoke_applies_without_restart(store):
    tok = store.add("notes")
    serving = TokenStore(store.path)
    assert serving.check(tok) == "notes"
    assert TokenStore(store.path).revoke("notes") is True
    assert serving.check(tok) is None
    assert store.revoke("notes") is False


def test_add_applies_without_restart(store):
    serving = TokenStore(store.path)
    assert serving.check("x") is None
    tok = TokenStore(store.path).add("notes")
    assert serving.check(tok) == "notes"


def test_duplicate_app_refused(store):
    store.add("notes")
    with pytest.raises(ValueError):
        store.add("notes")


def test_bad_app_name_refused(store):
    with pytest.raises(ValueError):
        store.add("Bad Name")


def test_cli_token_add_prints_token_once(config_home, capsys):
    assert main(["token", "add", "notes"]) == 0
    tok = capsys.readouterr().out.strip()
    assert TokenStore(config_home / "tokens.json").check(tok) == "notes"
    assert main(["token", "list"]) == 0
    assert tok not in capsys.readouterr().out


def test_cli_token_list_shows_apps_not_tokens(config_home, capsys):
    main(["token", "add", "notes"])
    tok = capsys.readouterr().out.strip()
    main(["token", "add", "other"])
    capsys.readouterr()
    assert main(["token", "list"]) == 0
    out = capsys.readouterr().out
    assert "notes" in out and "other" in out and tok not in out


def test_cli_token_revoke(config_home, capsys):
    main(["token", "add", "notes"])
    capsys.readouterr()
    assert main(["token", "revoke", "notes"]) == 0
    assert main(["token", "revoke", "notes"]) == 1
