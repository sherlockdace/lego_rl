"""lego-rl: Composable agent environments, verifiers, sandboxes, and evaluation."""

from __future__ import annotations

import sys
from collections.abc import Sequence

__version__ = "0.1.0"

__all__ = ["__version__", "main"]


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for ``uv run lego-rl`` (supports ``check-data`` and ``--version``)."""
    from lego_rl.cli import main as _cli_main

    code = _cli_main(argv)
    if code != 0:
        sys.exit(code)
