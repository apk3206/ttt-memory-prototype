"""Entry point for the first Phase 1 TTT-Linear experiment."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ttt.legacy_impl.train import main


if __name__ == "__main__":
    main()
