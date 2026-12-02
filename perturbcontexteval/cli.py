"""Command-line entry point for PerturbContextEval."""
from __future__ import annotations

from perturbcontextalign.cli import main as _implementation_main


def main(argv: list[str] | None = None) -> int:
    return _implementation_main(argv, prog="perturbcontexteval")


if __name__ == "__main__":
    raise SystemExit(main())
