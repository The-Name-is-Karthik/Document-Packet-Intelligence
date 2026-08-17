from __future__ import annotations

import os
import time
from typing import Any

from src.stage1.crf_smoother import decode_boundaries
from src.stage1.fast_screening import FastScreeningClassifier
from src.stage1.pass2_slm import Pass2SeamClassifier
from src.utils.config import load_config


class Stage1Pipeline:
    """Pass 1 HGB + optional Pass 2 Qwen yes/no vote on 0.40–0.70 + Pass 3 Viterbi."""

    def __init__(
        self,
        regime: str = "SHORT",
        classifier: FastScreeningClassifier | None = None,
        pass2: bool | None = None,
        pass2_clf: Pass2SeamClassifier | None = None,
    ):
        self.cfg = load_config()
        self.regime = regime.upper()
        self.classifier = classifier or FastScreeningClassifier()
        env_p2 = os.environ.get("STAGE1_PASS2", "").lower() in ("1", "true", "yes")
        self.pass2 = self.cfg.stage1.pass2_enabled if pass2 is None else pass2
        if pass2 is None and env_p2:
            self.pass2 = True
        self.pass2_clf = pass2_clf
        self.threshold = (
            self.cfg.stage1.short_threshold
            if self.regime == "SHORT"
            else self.cfg.stage1.long_threshold
        )

    def process_stream(self, pages: list[dict[str, Any]]) -> dict[str, Any]:
        pages = sorted(pages, key=lambda p: p["position"])
        if not pages:
            return {"boundaries": [], "probs": [], "documents": []}

        t0 = time.perf_counter()
        self.classifier.extractor.precompute(pages)

        probs = [1.0]
        routes: list[str] = ["forced_root"]
        n_pass2 = 0
        for i in range(1, len(pages)):
            p = self.classifier.predict_proba(pages[i - 1], pages[i])
            route = self.classifier.route(p)
            if self.pass2:
                if self.pass2_clf is None:
                    self.pass2_clf = Pass2SeamClassifier(
                        n_tokens=self.cfg.stage1.tail_tokens,
                        low=self.cfg.stage1.pass2_low,
                        high=self.cfg.stage1.pass2_high,
                    )
                if self.pass2_clf.should_query(pages[i - 1], pages[i], p):
                    p = self.pass2_clf.refine_pair(pages[i - 1], pages[i], p)
                    route = self.classifier.route(p)
                    n_pass2 += 1
            probs.append(p)
            routes.append(route)

        final = decode_boundaries(
            probs,
            threshold=self.threshold,
            stay=self.cfg.stage1.viterbi_stay,
            orphan_threshold=self.cfg.stage1.orphan_threshold,
        )

        documents = []
        starts = [i for i, b in enumerate(final) if b == 1]
        starts.append(len(pages))
        for s, e in zip(starts[:-1], starts[1:]):
            group = pages[s:e]
            documents.append(
                {
                    "doc_id": f"DOC-{len(documents) + 1:03d}",
                    "page_span": [group[0]["position"], group[-1]["position"]],
                    "positions": [p["position"] for p in group],
                    "split_confidence": round(float(max(probs[s:e])), 4),
                    "n_pages": len(group),
                }
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(pages) - 1)
        return {
            "boundaries": final,
            "probs": probs,
            "routes": routes,
            "documents": documents,
            "latency_ms_per_pair": round(elapsed_ms, 2),
            "regime": self.regime,
            "n_pass2": n_pass2,
        }

    def process_streams(self, streams: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        results = {}
        for sid, pages in streams.items():
            results[sid] = self.process_stream(pages)
        return results
