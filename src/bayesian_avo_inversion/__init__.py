from __future__ import annotations

import argparse
from pathlib import Path

from .reproduce import run_reproduction


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bayesian-avo-inversion",
        description="Reproduce the synthetic results from Buland and Omre (2003).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    reproduce_parser = subparsers.add_parser(
        "reproduce",
        help="Run the synthetic reproduction pipeline and write figures/tables.",
    )
    reproduce_parser.add_argument(
        "--output-dir",
        default="outputs/reproduction",
        help="Directory for generated figures and tables.",
    )

    args = parser.parse_args()

    if args.command == "reproduce":
        output_dir = Path(args.output_dir).resolve()
        run_reproduction(output_dir)
