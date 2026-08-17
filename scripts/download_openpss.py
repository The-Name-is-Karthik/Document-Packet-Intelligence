#!/usr/bin/env python3
"""Download openpss-mirror SHORT/LONG train+test slices to data/."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.openpss import save_openpss_slice  # noqa: E402


def main() -> None:
    if os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])

    for regime in ("SHORT", "LONG"):
        print(f"Downloading openpss-mirror {regime}...")
        train_p, test_p = save_openpss_slice(regime=regime)
        print(f"  train -> {train_p}")
        print(f"  test  -> {test_p}")


if __name__ == "__main__":
    main()
