from __future__ import annotations

import numpy as np

from src.stage1.crf_smoother import anti_orphan_filter, viterbi_smooth
from src.stage1.feature_extractor import FeatureExtractor


def test_pair_feature_dim_consistency():
    ext = FeatureExtractor.__new__(FeatureExtractor)
    ext._text_cache = {
        "s:0": np.random.randn(384).astype(np.float32),
        "s:1": np.random.randn(384).astype(np.float32),
    }
    n = np.linalg.norm(ext._text_cache["s:0"])
    ext._text_cache["s:0"] /= n
    n = np.linalg.norm(ext._text_cache["s:1"])
    ext._text_cache["s:1"] /= n
    ext._vision_cache = {
        "s:0": np.random.randn(576).astype(np.float32),
        "s:1": np.random.randn(576).astype(np.float32),
    }
    for k in ext._vision_cache:
        n = np.linalg.norm(ext._vision_cache[k])
        ext._vision_cache[k] /= n

    prev = {"stream_id": "s", "position": 0, "text": "hello"}
    curr = {"stream_id": "s", "position": 1, "text": "world"}
    f1 = ext.pair_features(prev, curr)
    f2 = ext.pair_features(prev, curr)
    assert f1.shape == f2.shape == (388,)
    assert np.allclose(f1, f2)


def test_viterbi_forces_first_boundary():
    probs = [0.2, 0.9, 0.1, 0.85, 0.2]
    path = viterbi_smooth(probs, stay=0.72)
    assert path[0] == 1


def test_anti_orphan_removes_weak_single_page():
    boundaries = [1, 1, 1, 0]
    probs = [1.0, 0.3, 0.9, 0.1]
    out = anti_orphan_filter(boundaries, probs, orphan_threshold=0.60)
    assert out[1] == 0
    assert out[0] == 1


def test_decode_forces_root():
    from src.stage1.crf_smoother import decode_boundaries

    path = decode_boundaries([0.2, 0.1, 0.1], threshold=0.8)
    assert path[0] == 1
