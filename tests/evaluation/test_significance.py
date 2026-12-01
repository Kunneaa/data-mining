"""t-test hiệu chỉnh Nadeau–Bengio cho hiệu số theo fold của CV lặp."""

import numpy as np
import pytest
from scipy import stats

from paper_priority.modules.evaluation import corrected_resampled_ttest


def test_matches_hand_computed_corrected_statistic() -> None:
    diffs = np.array([1.0, 2.0, 3.0, 4.0])  # trung bình 2.5, phương sai mẫu 5/3
    t, p = corrected_resampled_ttest(diffs, n_train=4, n_test=1)
    expected_t = 2.5 / np.sqrt((1 / 4 + 1 / 4) * 5 / 3)
    assert t == pytest.approx(expected_t)
    assert p == pytest.approx(2 * stats.t.sf(expected_t, df=3))


def test_correction_is_more_conservative_than_the_naive_paired_ttest() -> None:
    diffs = np.random.default_rng(0).normal(0.01, 0.02, 15)  # 3 lần lặp x 5 fold
    t, p = corrected_resampled_ttest(diffs, n_train=1995, n_test=499)
    naive = stats.ttest_1samp(diffs, 0.0)
    assert abs(t) < abs(naive.statistic)
    assert p > naive.pvalue


@pytest.mark.parametrize(
    ("diffs", "expected"),
    [([0.0, 0.0, 0.0], (0.0, 1.0)), ([0.2, 0.2], (np.inf, 0.0)), ([-0.1, -0.1], (-np.inf, 0.0))],
)
def test_constant_differences_have_zero_variance(diffs, expected) -> None:
    assert corrected_resampled_ttest(np.array(diffs), n_train=4, n_test=1) == expected


@pytest.mark.parametrize(
    ("diffs", "n_train", "n_test"),
    [([0.1], 4, 1), ([0.1, np.nan], 4, 1), ([0.1, 0.2], 0, 1), ([0.1, 0.2], 4, 0)],
)
def test_rejects_invalid_input(diffs, n_train, n_test) -> None:
    with pytest.raises(ValueError, match=r"need at least 2|finite|positive"):
        corrected_resampled_ttest(np.array(diffs), n_train, n_test)
