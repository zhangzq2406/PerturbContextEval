"""Command-line entry point. All analysis choices come from an explicit config."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .runner import run_config


def main(argv: list[str] | None = None, *, prog: str = "perturbcontextalign") -> int:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="evaluate a condition-level input config")
    evaluate.add_argument("config", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = run_config(args.config, args.output)
    except (ValueError, TypeError, KeyError, FileNotFoundError, FileExistsError, MemoryError) as error:
        print(f"Input/evaluation error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"status": "completed", "dataset": report.dataset,
                      "tasks": len(report.tasks), "metric_rows": len(report.results),
                      "output": str(args.output)}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
