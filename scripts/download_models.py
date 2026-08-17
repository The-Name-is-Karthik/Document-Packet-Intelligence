#!/usr/bin/env python3
"""Pre-cache model checkpoints for offline use (HF_HOME / ~/.cache/huggingface)."""

from __future__ import annotations

import os

from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
from torchvision import models


def main() -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    kwargs = {"token": token} if token else {}

    print("Caching text embedder...")
    SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        **({"use_auth_token": token} if token else {}),
    )

    print("Caching MobileNetV3-Small...")
    models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)

    print("Caching Qwen2.5-0.5B-Instruct (Pass 2)...")
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", **kwargs)
    AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", **kwargs)

    print("Done. Models cached in HF_HOME / ~/.cache/huggingface")
    print("Skipped English MS MARCO reranker (not used).")


if __name__ == "__main__":
    main()
