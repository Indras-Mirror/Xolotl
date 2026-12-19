"""`python3 -m xolotl_models ...` -> the `xolotl` command (see xolotl_models/cli.py)."""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
