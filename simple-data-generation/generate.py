#!/usr/bin/env python3
"""Thin wrapper — delegates to the ``yet_another_data_gen`` package.

Kept for backward compatibility so that ``uv run generate.py …`` (and
any existing scripts that invoke this file) continue to work unchanged.
"""

import sys
from pathlib import Path

# Ensure the src/ package root is on sys.path so that the import below
# works regardless of whether the package was installed via ``uv sync``.
_src = Path(__file__).resolve().parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from yet_another_data_gen.cli import main

if __name__ == "__main__":
    main()
