from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[2]


def get_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class Stage1Cfg(BaseModel):
    text_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    vision_model: str = "mobilenet_v3_small"
    tail_tokens: int = 200
    head_tokens: int = 200
    high_threshold: float = 0.85
    low_threshold: float = 0.15
    orphan_threshold: float = 0.60
    short_threshold: float = 0.62
    long_threshold: float = 0.48
    viterbi_stay: float = 0.72
    type_labels: list[str] = Field(default_factory=list)
    pass2_enabled: bool = False
    pass2_blend: float = 0.6  # unused (vote, not blend); kept for old yaml
    pass2_low: float = 0.40
    pass2_high: float = 0.70


class AppConfig(BaseModel):
    device: str = "auto"
    paths: dict[str, str] = Field(default_factory=dict)
    stage1: Stage1Cfg = Field(default_factory=Stage1Cfg)

    @property
    def resolved_device(self) -> str:
        if self.device in ("auto", "", None):
            return get_device()
        return self.device

    def path(self, key: str) -> Path:
        rel = self.paths.get(key, key)
        p = Path(rel)
        if not p.is_absolute():
            p = ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path) if path else ROOT / "configs" / "default.yaml"
    data: dict[str, Any] = {}
    if cfg_path.exists():
        data = yaml.safe_load(cfg_path.read_text()) or {}
    return AppConfig(**data)
