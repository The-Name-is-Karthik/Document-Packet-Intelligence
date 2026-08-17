from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

from src.ingestion.openpss import collect_pairs
from src.stage1.feature_extractor import FeatureExtractor
from src.utils.config import ROOT, load_config


class FastScreeningClassifier:
  """Pass 1: HistGradientBoosting with isotonic calibration."""

  def __init__(self, model_path: Path | None = None, extractor: FeatureExtractor | None = None):
    self.cfg = load_config()
    self.model_path = model_path or ROOT / "models" / "boundary_hgb.joblib"
    self.extractor = extractor or FeatureExtractor()
    self.model: CalibratedClassifierCV | None = None
    if self.model_path.exists():
      self.model = joblib.load(self.model_path)

  def _class_weight_pos(self, y: np.ndarray, eps: float = 1e-6) -> float:
    n_pos = int(y.sum())
    n_total = len(y)
    return (n_total - n_pos) / (n_pos + eps)

  def fit(
    self,
    pairs: list[tuple[dict[str, Any], dict[str, Any], int]],
    *,
    precomputed: bool = False,
  ) -> None:
    if not precomputed:
      pages: dict[str, dict[str, Any]] = {}
      for a, b, _ in pairs:
        pages[self.extractor._page_key(a)] = a
        pages[self.extractor._page_key(b)] = b
      self.extractor.precompute(list(pages.values()))

    X = np.stack([self.extractor.pair_features(a, b) for a, b, _ in pairs])
    y = np.array([label for _, _, label in pairs], dtype=int)
    w_pos = self._class_weight_pos(y)
    sample_weight = np.where(y == 1, w_pos, 1.0)

    base = HistGradientBoostingClassifier(
      max_iter=300,
      learning_rate=0.08,
      max_depth=6,
      random_state=42,
    )
    self.model = CalibratedClassifierCV(base, method="isotonic", cv=3)
    self.model.fit(X, y, sample_weight=sample_weight)
    self.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(self.model, self.model_path)

  def predict_proba(self, prev: dict[str, Any], curr: dict[str, Any]) -> float:
    x = self.extractor.pair_features(prev, curr).reshape(1, -1)
    if self.model is None:
      # Heuristic fallback before training
      t_prev = self.extractor._text_vec(prev)
      t_curr = self.extractor._text_vec(curr)
      cos_t = float(np.dot(t_prev, t_curr))
      return float(min(0.99, max(0.01, 1.0 - cos_t)))
    return float(self.model.predict_proba(x)[0, 1])

  def route(self, p_split: float) -> str:
    if p_split >= self.cfg.stage1.high_threshold:
      return "confirmed_split"
    if p_split <= self.cfg.stage1.low_threshold:
      return "confirmed_continue"
    return "borderline"
