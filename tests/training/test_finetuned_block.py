"""Khối encoder fine-tune: đọc đúng dự đoán của lần lặp và từ chối cache có thể rò nhãn."""

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from paper_priority.modules.training import FT_BLOCK_DIM, RepeatSplit, finetuned_block_features
from paper_priority.modules.training.finetuned_block import AVG5S_ENCODERS, avg5s_features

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


def test_avg5s_averages_five_encoders_and_checks_each_cache(tmp_path) -> None:
    full, pred, path = _toy(tmp_path)
    full["Label"] = 2
    split = _split(0)
    targets = full.loc[split.train, ["id", "Label"]].to_numpy(dtype="<i8")
    fingerprint = hashlib.sha256(targets.tobytes()).hexdigest()
    with np.load(path) as cache:
        common = {"ids": cache["ids"], "fold": cache["fold"]}
    expected = []
    for i, key in enumerate(AVG5S_ENCODERS):
        member = tmp_path / f"title_ft_{key}_s42.npz"
        values = (pred / (i + 1)).astype(np.float32)
        expected.append(values[0].astype(float))
        np.savez(member, pred=values, train_target_sha256=fingerprint, **common)
    avg, science = avg5s_features(tmp_path, 42, full, split, 0)
    assert avg.dtype == np.float64
    np.testing.assert_array_equal(avg, np.mean(expected, axis=0).astype(np.float32))
    np.testing.assert_array_equal(science, (expected[3] + expected[4]) / 2)

    for bad, message in [("wrong", "different training targets"), (None, "no training target")]:
        extra = {"train_target_sha256": bad} if bad else {}
        np.savez(member, pred=pred, **common, **extra)
        with pytest.raises(ValueError, match=message):
            avg5s_features(tmp_path, 42, full, split, 0)
    pred[0, 1, 1] = np.nan
    np.savez(member, pred=pred, train_target_sha256=fingerprint, **common)
    with pytest.raises(ValueError, match="invalid ordinal"):
        avg5s_features(tmp_path, 42, full, split, 0)


def test_science_only_changes_screening_and_keeps_the_gain_order() -> None:
    from paper_priority.modules.evaluation import keep_mask
    from paper_priority.modules.reporting import PoolPredictions
    from paper_priority.modules.training.calibration import SCIENCE_CUTOFF, science_screen

    ids = np.arange(10)
    gain = np.linspace(1, 0, len(ids))
    worth = np.linspace(0.6, 0.4, len(ids))
    science = np.linspace(0, 1, len(ids))
    front = np.zeros(len(ids), dtype=bool)
    pool = PoolPredictions(ids % 5 + 1, ids, gain.copy(), worth.copy(), front, 0.25, 0.52)
    screened = science_screen(pool, ids, worth, science)
    np.testing.assert_array_equal(screened, (worth + science) / 2)
    np.testing.assert_array_equal(pool.g, gain)
    np.testing.assert_array_equal(pool.w, worth)
    selected = keep_mask(pool.g, screened, front, *SCIENCE_CUTOFF)
    np.testing.assert_array_equal(ids[selected], np.arange(4, 10))
