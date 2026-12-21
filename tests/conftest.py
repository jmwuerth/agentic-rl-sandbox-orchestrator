from __future__ import annotations

import sys
from pathlib import Path

# Allow `pytest` to run from the repo root without requiring editable install.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
