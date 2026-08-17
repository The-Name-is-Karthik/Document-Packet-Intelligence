from __future__ import annotations

import numpy as np


def viterbi_smooth(
    probs: list[float],
    stay: float = 0.72,
) -> list[int]:
    """Linear-chain Viterbi. State 1 = new document boundary."""
    n = len(probs)
    if n == 0:
        return []
    trans = np.array(
        [
            [stay, 1.0 - stay],
            [0.85, 0.15],
        ]
    )
    log_trans = np.log(trans + 1e-12)
    emit = np.zeros((n, 2))
    for i, p in enumerate(probs):
        p = min(1.0 - 1e-6, max(1e-6, float(p)))
        emit[i, 1] = np.log(p)
        emit[i, 0] = np.log(1.0 - p)
    emit[0, 1] = 0.0
    emit[0, 0] = -1e9

    dp = np.full((n, 2), -1e12)
    bp = np.zeros((n, 2), dtype=int)
    dp[0] = emit[0]
    for t in range(1, n):
        for s in range(2):
            scores = dp[t - 1] + log_trans[:, s]
            bp[t, s] = int(np.argmax(scores))
            dp[t, s] = scores[bp[t, s]] + emit[t, s]

    path = [0] * n
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    path[0] = 1
    return path


def decode_boundaries(
    probs: list[float],
    threshold: float = 0.62,
    stay: float = 0.72,
    orphan_threshold: float = 0.60,
) -> list[int]:
    """Viterbi + threshold + anti-orphan. Used at inference and for threshold sweeps."""
    if not probs:
        return []
    smoothed = viterbi_smooth(probs, stay=stay)
    smoothed = anti_orphan_filter(smoothed, probs, orphan_threshold=orphan_threshold)
    final = [1]
    for i in range(1, len(probs)):
        if smoothed[i] == 1 and probs[i] >= threshold * 0.7:
            final.append(1)
        elif probs[i] >= threshold:
            final.append(1)
        else:
            final.append(0)
    final[0] = 1
    mixed = [1.0 if b else min(probs[i], 0.45) for i, b in enumerate(final)]
    mixed[0] = 1.0
    final = viterbi_smooth(mixed, stay=stay)
    return anti_orphan_filter(final, probs, orphan_threshold=orphan_threshold)


def anti_orphan_filter(
    boundaries: list[int],
    probs: list[float],
    orphan_threshold: float = 0.60,
) -> list[int]:
    """Remove isolated 1-page splits with weak boundary confidence."""
    out = boundaries[:]
    n = len(out)
    if n < 3:
        return out
    i = 1
    while i < n - 1:
        if out[i] == 1 and out[i + 1] == 1 and probs[i] < orphan_threshold:
            # single-page doc between two boundaries
            out[i] = 0
        i += 1
    out[0] = 1
    return out
