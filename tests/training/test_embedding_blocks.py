"""Khối embedding bổ sung: đúng hình dạng và không rò nhãn của chính hàng được đánh giá."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from paper_priority.modules.training import BLOCK_DIM, RepeatSplit, embedding_block_features


def _toy(seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_train, n_test = 60, 10
    full = pd.DataFrame(
        {
            "id": np.arange(700, 700 + n_train + n_test),
            "Label": np.r_[rng.integers(1, 6, n_train).astype(float), np.full(n_test, np.nan)],
        }
    )
    x = rng.standard_normal((n_train + n_test, 8)).astype(np.float32)
    return full, x / np.linalg.norm(x, axis=1, keepdims=True)


def _run(full: pd.DataFrame, x: np.ndarray, tune: bool = False) -> np.ndarray:
    train = np.arange(60)
    folds = list(KFold(5, shuffle=True, random_state=0).split(train))
    split = RepeatSplit(folds, train, np.arange(60, 70))
    return embedding_block_features(full, x, split, seed=0, tune=tune)


def test_shape_and_finite() -> None:
    full, x = _toy()
    out = _run(full, x)
    assert out.shape == (70, BLOCK_DIM)
    assert np.isfinite(out).all()


@pytest.mark.parametrize("tune", [False, True])
def test_oof_row_ignores_its_own_label(tune) -> None:
    full, x = _toy()
    base = _run(full, x, tune)
    flipped = full.copy()
    flipped.loc[0, "Label"] = 6.0 - flipped.loc[0, "Label"]
    out = _run(flipped, x, tune)
    np.testing.assert_allclose(out[0], base[0])  # hàng 0 chỉ thấy nhãn của fold khác
    assert not np.allclose(out[1:60], base[1:60])  # nhãn đổi có ảnh hưởng tới hàng khác
