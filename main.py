"""Compatibility entry point. Prefer ``uv run handbridge`` or ``python -m handbridge``."""

from handbridge.app import main

if __name__ == "__main__":
    raise SystemExit(main())
