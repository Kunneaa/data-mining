"""Chọn ngưỡng priority = 0 và hai bản nested CV (hồi quy cho fix c23703a: offset chung giữa các fold)."""

import numpy as np
import pandas as pd
import pytest

from paper_priority.modules.evaluation import (
    BETA_GRID,
    KEEP_GRID,
    cutoff_priority,
    evaluate_private_splits,
    keep_mask,
    run_nested_cutoff_procedure,
    run_nested_threshold_eval,
    select_cutoff,
)


def _inputs(outlier_g: np.ndarray):
    """100 bài thường + 5 bài nhãn 1 có g cực thấp, w thấp nhất (luôn bị loại), một bài mỗi fold."""
    rng = np.random.default_rng(7)
    y = rng.integers(1, 6, 100).astype(float)
    w = (y > 1) * 0.6 + rng.uniform(0, 0.4, 100)
    g = (y - 1) / 4 + rng.normal(0, 0.1, 100)
    strat = list(np.where(y > 1, "pos", "neg"))
    y = np.concatenate([y, np.ones(5)])
    w = np.concatenate([w, np.full(5, -1.0)])
    g = np.concatenate([g, outlier_g])
    return y, np.arange(len(y)), g, w, np.zeros(len(y)), pd.Series([*strat] + ["out"] * 5)


def test_nested_score_ignores_how_far_excluded_outliers_sit() -> None:
    near_first = run_nested_threshold_eval(*_inputs(np.array([-5.0, -10.0, -20.0, -40.0, -80.0])))
    far_first = run_nested_threshold_eval(*_inputs(np.array([-80.0, -40.0, -20.0, -10.0, -5.0])))
    assert near_first == pytest.approx(far_first)


def test_nested_score_is_a_valid_metric_triplet() -> None:
    score, q, r = run_nested_threshold_eval(*_inputs(np.full(5, -9.0)))
    assert 0 < q <= 1 and 0 < r <= 1
    assert score == pytest.approx(2 * q * r / (q + r))


def test_cutoff_priority_keeps_the_top_share_without_frontmatter_and_orders_by_gain() -> None:
    g = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.6, 0.3, 0.5, 0.4, 0.0])
    w = g.copy()
    is_fm = np.zeros(10)
    is_fm[0] = 1.0  # điểm cao nhất nhưng là frontmatter
    prio = cutoff_priority(g, w, is_fm, beta=0.5, keep=0.5)
    assert np.flatnonzero(prio > 0).tolist() == [
        1,
        3,
        5,
        7,
    ]  # top 5 theo điểm chọn, trừ frontmatter
    assert np.argsort(-prio[prio > 0]).tolist() == [0, 1, 2, 3]  # thứ tự theo g
    shifted = cutoff_priority(g, w, is_fm, 0.5, 0.5, g_floor=-1.0)
    np.testing.assert_allclose(shifted[prio > 0] - prio[prio > 0], 1.0)  # chỉ đổi mốc dời


def test_keep_mask_is_the_quantile_rule() -> None:
    g, w, is_fm = np.array([0.9, 0.5, 0.1, 0.7]), np.array([0.8, 0.6, 0.2, 0.9]), np.zeros(4)
    assert keep_mask(g, w, is_fm, 0.0, 0.5).tolist() == [True, False, False, True]


def _pool(n: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    y = rng.integers(1, 6, n).astype(float)
    w = (y > 1) * 0.5 + rng.uniform(0, 0.7, n)
    g = (y - 1) / 4 + rng.normal(0, 0.25, n)
    strat = pd.Series(np.where(y > 1, "pos", "neg"))
    return y, np.arange(n), g, w, np.zeros(n), strat


def test_select_cutoff_returns_the_best_cell_of_the_grid() -> None:
    y, ids, g, w, is_fm, _ = _pool()
    cells = {
        (b, k): evaluate_private_splits(y, cutoff_priority(g, w, is_fm, b, k), ids, 298, 200)[:2]
        for b in BETA_GRID
        for k in KEEP_GRID
    }
    best = max(cells, key=lambda c: cells[c][0])
    assert select_cutoff(y, ids, g, w, is_fm) == (*best, *cells[best])


def test_nested_cutoff_procedure_is_seeded_and_returns_valid_metrics() -> None:
    args = _pool()
    score, q, r, sim, sim_std, chosen = run_nested_cutoff_procedure(*args)
    assert score == pytest.approx(2 * q * r / (q + r))
    assert 0 < sim <= 1 and sim_std >= 0
    assert len(chosen) == 5 and all(b in BETA_GRID and k in KEEP_GRID for b, k in chosen)
    assert run_nested_cutoff_procedure(*args)[:5] == (score, q, r, sim, sim_std)
