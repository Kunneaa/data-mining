"""Metric theo đặc tả trang Evaluation của cuộc thi."""

import numpy as np
import pytest

from paper_priority.modules.evaluation import compute_competition_metric, evaluate_private_splits


def test_ties_broken_by_ascending_string_id_and_zero_excluded() -> None:
    y = np.array([5.0, 1.0, 3.0])
    priority = np.array([2.0, 2.0, 0.0])
    ids = np.array([10, 9, 1])
    score, q, r = compute_competition_metric(y, priority, ids)
    w1, w2 = 1.0, 1.0 / np.log2(3)
    expected_q = (w1 * 1.0 + w2 * 0.0) / (w1 + w2)  # "10" < "9" theo chuỗi nên bài y=5 đứng đầu
    assert q == pytest.approx(expected_q)
    assert r == pytest.approx(0.5)
    assert score == pytest.approx(2 * expected_q * 0.5 / (expected_q + 0.5))


def test_empty_recommendation_scores_zero() -> None:
    result = compute_competition_metric(np.array([3.0, 1.0]), np.zeros(2), np.array([1, 2]))
    assert result == (0.0, 0.0, 0.0)


def test_private_split_simulation_is_seeded_and_perfect_when_all_worthwhile() -> None:
    y = np.full(40, 5.0)
    prio = np.linspace(1.0, 2.0, 40)
    ids = np.arange(40)
    assert evaluate_private_splits(y, prio, ids, n_splits=20) == pytest.approx((1.0, 0.0, 1.0, 1.0))
    y_mix = np.tile([1.0, 3.0, 5.0, 2.0], 10)
    first = evaluate_private_splits(y_mix, prio, ids, n_splits=20, seed=3)
    assert evaluate_private_splits(y_mix, prio, ids, n_splits=20, seed=3) == first
