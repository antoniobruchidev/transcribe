"""Command line entry point."""

import argparse
from pathlib import Path

from transcribe.config import config_dir
from transcribe.tokens import TokenStore

COMMANDS = {
    "serve": "run the transcription server",
    "setup": "interactive first-time setup",
    "download": "download the speech model",
    "token": "manage API tokens",
}


def _not_implemented(args: argparse.Namespace) -> int:
    print("not implemented yet")
    return 1


def _serve(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from transcribe.config import load_settings
    from transcribe.serve import serve

    overrides = {k: v for k, v in (("host", args.host), ("port", args.port),
                                   ("tls_cert", args.tls_cert), ("tls_key", args.tls_key))
                 if v is not None}
    serve(replace(load_settings(), **overrides))
    return 0


def _setup(args: argparse.Namespace) -> int:
    import subprocess

    from huggingface_hub import snapshot_download

    from transcribe.setup_cmd import capture_output, real_tester, run_setup

    return run_setup(input, print, lambda cmd: subprocess.run(cmd).returncode,
                     lambda model: Path(snapshot_download(model)), real_tester,
                     capture=capture_output, service=args.service)


def _selftest(args: argparse.Namespace) -> int:
    from transcribe.config import load_settings
    from transcribe.setup_cmd import real_tester

    try:
        real_tester(load_settings())
    except Exception as e:
        print(f"{type(e).__name__}: {e}")
        return 1
    print("OK")
    return 0


def _download(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    from transcribe.config import load_settings
    from transcribe.setup_cmd import run_download

    return run_download(args.model or load_settings().model,
                        lambda model: Path(snapshot_download(model)))


def _token(args: argparse.Namespace) -> int:
    if args.action != "list" and not args.app:
        print(f"usage: transcribe token {args.action} <app>")
        return 2
    store = TokenStore(config_dir() / "tokens.json")
    if args.action == "add":
        try:
            print(store.add(args.app))
        except ValueError as e:
            print(e)
            return 1
    elif args.action == "list":
        for app in store.apps():
            print(app)
    else:
        if not store.revoke(args.app):
            print(f"no token for {args.app!r}")
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transcribe", description="Whisper speech-to-text service")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")
    for name, help_text in {**COMMANDS, "selftest": None}.items():
        p = sub.add_parser(name, **({"help": help_text} if help_text else {}))
        p.set_defaults(func={"token": _token, "serve": _serve, "setup": _setup,
                                     "download": _download,
                                     "selftest": _selftest}.get(name, _not_implemented))
        if name == "serve":
            p.add_argument("--host")
            p.add_argument("--port", type=int)
            p.add_argument("--tls-cert")
            p.add_argument("--tls-key")
        if name == "setup":
            p.add_argument("--service", action="store_true",
                           help="also install and start the background service (systemd or launchd)")
        if name == "download":
            p.add_argument("model", nargs="?")
        if name == "token":
            p.add_argument("action", choices=["add", "list", "revoke"])
            p.add_argument("app", nargs="?")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
