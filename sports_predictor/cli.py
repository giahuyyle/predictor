from __future__ import annotations

import argparse
import sys

from .core.registry import list_domains
from .domains.football.worldcup_2026.cli import main as worldcup_main


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="sports-predictor")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("domains", help="List supported prediction domains.")
    worldcup = subparsers.add_parser("worldcup", help="2026 World Cup predictor commands.")
    worldcup.add_argument("worldcup_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv[:1] if argv[:1] == ["domains"] else argv[:2])
    if args.command == "domains":
        for domain in list_domains():
            print(f"{domain.cli_label}: {domain.name} ({domain.sport}) - {domain.description}")
        return
    if args.command == "worldcup":
        worldcup_main(argv[1:])


if __name__ == "__main__":
    main()
