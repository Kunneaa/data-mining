"""Metric chính thức của cuộc thi và mô phỏng split Private 298 bài."""

import numpy as np

from paper_priority.shared.config import SEED


def compute_competition_metric(
    y_true: np.ndarray, priority: np.ndarray, ids: np.ndarray | None = None
) -> tuple[float, float, float]:
    """
    Exact competition evaluation metric:
      - Exclude priority == 0
      - Sort remaining papers descending by priority (ties broken by ascending str(id))
      - Q = sum(w_r * g_r) / sum(w_r), where w_r = 1/log2(r+1), g_r = (y_r - 1)/4
      - R = recall of worthwhile papers (y > 1)
      - Score = 2 * Q * R / (Q + R)
    """
    pos_mask = priority > 0
    total_worthwhile = np.sum(y_true > 1)
    if total_worthwhile == 0 or np.sum(pos_mask) == 0:
        return 0.0, 0.0, 0.0

    pos_idx = np.where(pos_mask)[0]
    if ids is not None:
        order = sorted(pos_idx, key=lambda idx: (-float(priority[idx]), str(ids[idx])))
    else:
        order = pos_idx[np.argsort(-priority[pos_idx])]

    y_sorted = y_true[order]
    ranks = np.arange(1, len(y_sorted) + 1)
    weights = 1.0 / np.log2(ranks + 1)
    gains = (y_sorted - 1.0) / 4.0

    q_val = float(np.sum(weights * gains) / np.sum(weights))
    r_val = float(np.sum(y_sorted > 1) / total_worthwhile)
    score = (2.0 * q_val * r_val / (q_val + r_val)) if (q_val + r_val) > 0 else 0.0
    return score, q_val, r_val


def evaluate_private_splits(
    y_true: np.ndarray,
    priority: np.ndarray,
    ids: np.ndarray,
    split_size: int = 298,
    n_splits: int = 200,
    seed: int = SEED,
) -> tuple[float, float, float, float]:
    """Simulate 298-paper unweighted Private splits drawn from target distribution (id >= 713)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    size = min(split_size, n // 2)
    scores, qs, rs = [], [], []
    for _ in range(n_splits):
        sub_idx = rng.choice(n, size=size, replace=False)
        s, q, r = compute_competition_metric(y_true[sub_idx], priority[sub_idx], ids[sub_idx])
        scores.append(s)
        qs.append(q)
        rs.append(r)
    return float(np.mean(scores)), float(np.std(scores)), float(np.mean(qs)), float(np.mean(rs))
