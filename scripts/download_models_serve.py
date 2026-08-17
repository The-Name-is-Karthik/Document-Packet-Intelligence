#!/usr/bin/env python3
"""Cache embedders needed to serve Stages 1–3 (no Qwen). Used in Docker build."""

from __future__ import annotations

import os

from sentence_transformers import SentenceTransformer
from torchvision import models


def main() -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    auth = {"use_auth_token": token} if token else {}

    print("Caching MiniLM (Stage 1 text + Stage 3 dense)...")
    SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", **auth)

    print("Caching MobileNetV3-Small (Stage 1 vision)...")
    models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    print("Done (serve bundle). Pass 2 Qwen is not included; set BUILD_PASS2=1 to add it.")


if __name__ == "__main__":
    main()
