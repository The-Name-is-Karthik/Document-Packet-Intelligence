from __future__ import annotations

from typing import Any

import numpy as np

from src.stage1.feature_extractor import FeatureExtractor
from src.utils.config import load_config

_KEYWORD_CUES: dict[str, tuple[str, ...]] = {
    "Invoice": ("invoice", "factuur", "rechnung", "factura", "vat", "btw", "amount due", "te betalen"),
    "Receipt": ("receipt", "kassabon", "beleg", "paid", "betaald", "change"),
    "Contract": ("contract", "overeenkomst", "agreement", "parties", "partijen", "hereby"),
    "Financial Statement": ("balance sheet", "profit and loss", "jaarrekening", "winst", "equity"),
    "Form / Application": ("application", "aanvraag", "form", "formulier", "please fill"),
    "Letter / Correspondence": ("dear", "geachte", "yours sincerely", "met vriendelijke groet", "subject:"),
    "Resume": ("curriculum vitae", "cv", "experience", "werkervaring", "education", "opleiding"),
    "Report": ("report", "rapport", "findings", "samenvatting", "executive summary"),
}


def apply_slm_type(lab: str, conf: float, slm_label: str | None) -> tuple[str, float]:
    """Use Qwen only to replace MiniLM `Other`. Keyword hits stay MiniLM."""
    if lab != "Other" or not slm_label or slm_label == "Other":
        return lab, conf
    return slm_label, round(max(conf, 0.55), 4)


class DocTypeClassifier:
    """Root-page type: MiniLM prototypes + keywords. Optional Qwen on `Other`."""

    def __init__(self, extractor: FeatureExtractor, labels: list[str] | None = None):
        cfg = load_config()
        self.extractor = extractor
        self.labels = labels or cfg.stage1.type_labels or list(_KEYWORD_CUES.keys()) + ["Other"]
        self._proto: dict[str, np.ndarray] = {}
        for lab in self.labels:
            cue = " ".join(_KEYWORD_CUES.get(lab, (lab,)))
            text = f"{lab}. {cue}"
            emb = self.extractor.text_model.encode(text, normalize_embeddings=True, show_progress_bar=False)
            self._proto[lab] = np.asarray(emb, dtype=np.float32)

    def predict(self, page: dict[str, Any], slm: Any | None = None) -> tuple[str, float]:
        lab, conf = self._predict_minilm(page)
        if slm is None or lab != "Other":
            return lab, conf
        return apply_slm_type(lab, conf, slm.predict_type(page, self.labels))

    def _predict_minilm(self, page: dict[str, Any]) -> tuple[str, float]:
        raw = (page.get("text") or "").lower()
        kw_hits: dict[str, int] = {}
        for lab, words in _KEYWORD_CUES.items():
            kw_hits[lab] = sum(1 for w in words if w in raw)
        t = self.extractor._text_vec(page)
        sims = {lab: float(np.dot(t, proto)) for lab, proto in self._proto.items()}
        blended = {}
        for lab in self.labels:
            s = sims.get(lab, 0.0)
            bonus = 0.08 * kw_hits.get(lab, 0)
            blended[lab] = s + bonus
        best = max(blended, key=blended.get)
        scores = np.array([blended[l] for l in self.labels], dtype=np.float64)
        scores = scores - scores.max()
        ex = np.exp(scores / 0.15)
        conf = float(ex[self.labels.index(best)] / ex.sum())
        if best != "Other" and kw_hits.get(best, 0) == 0 and sims.get(best, 0) < 0.25:
            best, conf = "Other", max(conf, 0.35)
        return best, round(conf, 4)
