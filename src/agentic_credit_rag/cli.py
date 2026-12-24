"""The ``acr`` command. ``main()`` is the only place configuration is read."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from agentic_credit_rag import __version__
from agentic_credit_rag.settings import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="acr", description="Ask an agent about the Quantum Corp term loan filings."
    )
    parser.add_argument("--version", action="version", version=f"acr {__version__}")
    return parser


def run(args: argparse.Namespace, settings: Settings) -> int:
    """Run one command. There are none yet: the corpus and index commands come first."""
    build_parser().print_help()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings()  # the one place configuration is read
    return run(args, settings)


if __name__ == "__main__":
    sys.exit(main())
