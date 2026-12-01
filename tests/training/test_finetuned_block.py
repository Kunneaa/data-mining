"""Khối encoder fine-tune: đọc đúng dự đoán của lần lặp và từ chối cache có thể rò nhãn."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from paper_priority.modules.training import FT_BLOCK_DIM, RepeatSplit, finetuned_block_features

N_TRAIN, N_TEST, N_REPEATS = 60, 10, 2


def _split(seed: int) -> RepeatSplit:
    train = np.arange(N_TRAIN)
    folds = list(KFold(5, shuffle=True, random_state=seed).split(train))
    return RepeatSplit(folds, train, np.arange(N_TRAIN, N_TRAIN + N_TEST))


def _toy(tmp_path, fold_seeds=(0, 1)) -> tuple[pd.DataFrame, np.ndarray, object]:
    """Bảng full, dự đoán (lần lặp, hàng, 4) và cache dựng cho các fold KFold(seed) của từng lần lặp."""
    n_rows = N_TRAIN + N_TEST
    full = pd.DataFrame({"id": np.arange(700, 700 + n_rows)})
    pred = np.random.default_rng(0).uniform(size=(N_REPEATS, n_rows, FT_BLOCK_DIM))
    fold_of = np.full((N_REPEATS, n_rows), -1, dtype=np.int8)
    for rep, seed in enumerate(fold_seeds):
        for fi, (_, ev) in enumerate(_split(seed).fold_rows()):
            fold_of[rep, ev] = fi
    path = tmp_path / "title_ft_toy_s0.npz"
    np.savez(path, ids=full["id"].to_numpy(), pred=pred.astype(np.float32), fold=fold_of)
    return full, pred, path


def test_returns_the_predictions_of_the_requested_repeat(tmp_path) -> None:
    full, pred, path = _toy(tmp_path)
    for rep, seed in enumerate((0, 1)):
        out = finetuned_block_features(path, full, _split(seed), rep)
        assert out.shape == (N_TRAIN + N_TEST, FT_BLOCK_DIM)
        np.testing.assert_allclose(out, pred[rep], rtol=1e-6)


def test_rejects_a_cache_built_for_other_folds(tmp_path) -> None:
    full, _, path = _toy(tmp_path)
    with pytest.raises(ValueError, match="other folds"):
        finetuned_block_features(path, full, _split(seed=7), 0)  # fold của lần chạy khác cache
    with pytest.raises(ValueError, match="other folds"):
        finetuned_block_features(path, full, _split(seed=0), 1)  # đúng fold nhưng sai lần lặp


def test_rejects_a_cache_that_predicted_test_rows_inside_a_fold(tmp_path) -> None:
    full, _, path = _toy(tmp_path)
    split = _split(seed=0)
    shifted = RepeatSplit(split.folds, split.train, np.arange(N_TRAIN - 1, N_TRAIN + N_TEST - 1))
    with pytest.raises(ValueError, match="other folds"):
        finetuned_block_features(path, full, shifted, 0)  # hàng "test" này từng nằm trong một fold


def test_rejects_a_cache_built_for_other_rows(tmp_path) -> None:
    full, _, path = _toy(tmp_path)
    other = full.assign(id=full["id"] + 1)
    with pytest.raises(ValueError, match="other rows"):
        finetuned_block_features(path, other, _split(seed=0), 0)


def test_missing_cache_is_an_error(tmp_path) -> None:
    full, _, _ = _toy(tmp_path)
    with pytest.raises(FileNotFoundError, match="build_ft_title_oof"):
        finetuned_block_features(tmp_path / "absent.npz", full, _split(seed=0), 0)
