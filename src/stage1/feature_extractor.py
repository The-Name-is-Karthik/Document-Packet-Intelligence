from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sentence_transformers import SentenceTransformer
from torchvision import models, transforms

from src.utils.config import load_config


class FeatureExtractor:
    """Batch-precompute page embeddings, then assemble pairwise feature vectors."""

    def __init__(self, device: str | None = None):
        self.cfg = load_config()
        self.device = device or self.cfg.resolved_device
        self.text_model = SentenceTransformer(self.cfg.stage1.text_model, device=self.device)
        self.vision_backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.vision_backbone.classifier = nn.Identity()
        self.vision_backbone.eval().to(self.device)
        self.img_tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self._text_cache: dict[str, np.ndarray] = {}
        self._vision_cache: dict[str, np.ndarray] = {}

    @property
    def text_dim(self) -> int:
        return int(self.text_model.get_sentence_embedding_dimension())

    def _page_key(self, page: dict[str, Any]) -> str:
        sid = page.get("stream_id", "unknown")
        pos = page.get("position", 0)
        return f"{sid}:{pos}"

    def precompute(self, pages: list[dict[str, Any]], batch_size: int = 8) -> None:
        """Encode text + vision, then drop pixel tensors. Vectors stay in RAM."""
        texts = [(p.get("text") or "")[:8000] for p in pages]
        keys = [self._page_key(p) for p in pages]
        for i in range(0, len(pages), batch_size):
            chunk_texts = texts[i : i + batch_size]
            chunk_keys = keys[i : i + batch_size]
            emb = self.text_model.encode(
                chunk_texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for k, v in zip(chunk_keys, emb):
                self._text_cache[k] = np.asarray(v, dtype=np.float32)

        with torch.no_grad():
            for i in range(0, len(pages), batch_size):
                tensors: list[torch.Tensor] = []
                batch_keys: list[str] = []
                for p, k in zip(pages[i : i + batch_size], keys[i : i + batch_size]):
                    img = p.get("image")
                    if img is None:
                        continue
                    if not isinstance(img, Image.Image):
                        img = Image.fromarray(np.asarray(img)).convert("RGB")
                    else:
                        img = img.convert("RGB")
                    tensors.append(self.img_tf(img))
                    batch_keys.append(k)
                    p["image"] = None
                if not tensors:
                    continue
                batch = torch.stack(tensors).to(self.device)
                feats = self.vision_backbone(batch).cpu().numpy()
                del batch, tensors
                for k, v in zip(batch_keys, feats):
                    n = np.linalg.norm(v)
                    self._vision_cache[k] = (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)

        zero_v = np.zeros(576, dtype=np.float32)
        if self._vision_cache:
            zero_v = np.zeros(next(iter(self._vision_cache.values())).shape, dtype=np.float32)
        for k in keys:
            self._vision_cache.setdefault(k, zero_v.copy())
        for p in pages:
            p["image"] = None

    def _text_vec(self, page: dict[str, Any]) -> np.ndarray:
        k = self._page_key(page)
        if k not in self._text_cache:
            emb = self.text_model.encode(
                (page.get("text") or "")[:8000],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self._text_cache[k] = np.asarray(emb, dtype=np.float32)
        return self._text_cache[k]

    def _vision_vec(self, page: dict[str, Any]) -> np.ndarray:
        k = self._page_key(page)
        return self._vision_cache.get(k, np.zeros(576, dtype=np.float32))

    def pair_features(self, prev: dict[str, Any], curr: dict[str, Any]) -> np.ndarray:
        t_prev = self._text_vec(prev)
        t_curr = self._text_vec(curr)
        v_prev = self._vision_vec(prev)
        v_curr = self._vision_vec(curr)

        pt = prev.get("text") or ""
        ct = curr.get("text") or ""
        len_ratio = (len(ct) + 1.0) / (len(pt) + 1.0)
        len_delta = abs(len(ct) - len(pt))

        cos_t = float(np.dot(t_prev, t_curr))
        cos_v = float(np.dot(v_prev, v_curr))
        delta_t = np.abs(t_curr - t_prev)

        return np.concatenate(
            [
                np.array([cos_t, len_ratio, len_delta, cos_v], dtype=np.float32),
                delta_t.astype(np.float32),
            ]
        )

    def feature_dim(self, sample_prev: dict[str, Any], sample_curr: dict[str, Any]) -> int:
        return int(self.pair_features(sample_prev, sample_curr).shape[0])

    def pair_features_batch(
        self,
        pages: list[dict[str, Any]],
    ) -> np.ndarray:
        self.precompute(pages)
        feats = []
        for i in range(1, len(pages)):
            feats.append(self.pair_features(pages[i - 1], pages[i]))
        if not feats:
            return np.zeros((0, self.text_dim + 4), dtype=np.float32)
        return np.stack(feats)
