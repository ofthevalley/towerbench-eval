"""Author-facing CLI entry point for ``towerbench-eval``."""
from __future__ import annotations

from .sdk_cli import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
