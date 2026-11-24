"""Command line entry point."""

import argparse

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
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=_token if name == "token" else _not_implemented)
        if name == "token":
            p.add_argument("action", choices=["add", "list", "revoke"])
            p.add_argument("app", nargs="?")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
