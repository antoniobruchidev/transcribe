"""Command line entry point."""

import argparse

COMMANDS = {
    "serve": "run the transcription server",
    "setup": "interactive first-time setup",
    "download": "download the speech model",
    "token": "manage API tokens",
}


def _not_implemented(args: argparse.Namespace) -> int:
    print("not implemented yet")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transcribe", description="Whisper speech-to-text service")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        sub.add_parser(name, help=help_text).set_defaults(func=_not_implemented)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
