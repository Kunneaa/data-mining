"""Trọng số mẫu khi huấn luyện: bài ngoài pool mục tiêu (id < TARGET_MIN_ID) được giảm trọng số."""

import numpy as np

from paper_priority.modules.datasets import TARGET_MIN_ID

EARLY_SAMPLE_WEIGHT = 0.7


def early_paper_weights(ids: np.ndarray) -> np.ndarray:
    """`EARLY_SAMPLE_WEIGHT` cho bài id < `TARGET_MIN_ID`, 1.0 cho bài trong pool mục tiêu."""
    return np.where(ids < TARGET_MIN_ID, EARLY_SAMPLE_WEIGHT, 1.0)
