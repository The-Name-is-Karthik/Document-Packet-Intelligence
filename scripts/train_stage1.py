#!/usr/bin/env python3
"""Train Stage 1 boundary classifier on openpss-mirror."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.openpss import collect_pairs, load_openpss  # noqa: E402
from src.stage1.fast_screening import FastScreeningClassifier  # noqa: E402


def _limit_streams(
    streams: dict[str, list[dict[str, Any]]], max_streams: int
) -> dict[str, list[dict[str, Any]]]:
    if max_streams <= 0:
        return streams
    keys = sorted(streams.keys())[:max_streams]
    return {k: streams[k] for k in keys}


def main() -> None:
    if os.environ.get("HF_TOKEN"):
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", os.environ["HF_TOKEN"])

    max_streams = int(os.environ.get("STAGE1_MAX_STREAMS", "0"))
    short_only = os.environ.get("STAGE1_SHORT_ONLY", "").lower() in ("1", "true", "yes")

    print("Loading openpss train...")
    streams_short = _limit_streams(load_openpss("SHORT", "train"), max_streams)
    if short_only:
        streams_long: dict[str, list] = {}
        print(f"SHORT-only smoke: {len(streams_short)} streams (max_streams={max_streams or 'all'})")
    else:
        streams_long = _limit_streams(load_openpss("LONG", "train"), max_streams)
        print(
            f"SHORT+LONG: {len(streams_short)} + {len(streams_long)} streams "
            f"(max_streams={max_streams or 'all'})"
        )
    pairs = collect_pairs(streams_short) + collect_pairs(streams_long)
    print(f"Training on {len(pairs)} pairs from {len(streams_short) + len(streams_long)} streams")

    clf = FastScreeningClassifier()
    clf.fit(pairs)
    print(f"Saved model -> {clf.model_path}")


if __name__ == "__main__":
    main()
