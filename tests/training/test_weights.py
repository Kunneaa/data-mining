"""Trọng số mẫu cho bài ngoài pool mục tiêu."""

import numpy as np

from paper_priority.modules.training import EARLY_SAMPLE_WEIGHT, early_paper_weights


def test_early_papers_are_down_weighted() -> None:
    assert EARLY_SAMPLE_WEIGHT == 0.7
    np.testing.assert_array_equal(
        early_paper_weights(np.array([0, 712, 713, 900])), [0.7, 0.7, 1.0, 1.0]
    )
