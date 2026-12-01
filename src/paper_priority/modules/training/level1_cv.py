"""Một khối Level-1 qua một lần lặp CV: OOF ở hàng train, hàng test = 0.5 TB các fold + 0.5 fit toàn train."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from paper_priority.modules.modeling import Level1Params, fit_predict_level1_block

from .weights import early_paper_weights


@dataclass(frozen=True)
class RepeatSplit:
    """Một lần lặp CV: các fold (chỉ số vào `train`), chỉ số hàng train và hàng test trong `full`."""

    folds: Sequence[tuple[np.ndarray, np.ndarray]]
    train: np.ndarray
    test: np.ndarray

    def fold_rows(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(ref, eval) theo chỉ số của `full` cho từng fold."""
        return [(self.train[tr_i], self.train[va_i]) for tr_i, va_i in self.folds]


# (dự đoán thứ bậc (n, 4), dự đoán worthwhile Ridge (n,)) -> dự đoán worthwhile của khối
WorthFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def ridge_worth(_ords: np.ndarray, worth: np.ndarray) -> np.ndarray:
    return worth


def binary_ridge_worth(ords: np.ndarray, worth: np.ndarray) -> np.ndarray:
    """Khối joint: TB của LR P(y > 1) và Ridge worthwhile."""
    return 0.5 * ords[:, 0] + 0.5 * worth


def level1_oof(
    full: pd.DataFrame,
    x_mat: np.ndarray | csr_matrix,
    split: RepeatSplit,
    params: Level1Params,
    worth_fn: WorthFn = ridge_worth,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ord (n_rows, 4), gain (n_rows,), worth (n_rows,)) của khối `params` trên `x_mat`.

    Hàng train: dự đoán OOF của fold chứa nó. Hàng test: 0.5 · TB dự đoán của các mô hình fold
    + 0.5 · dự đoán của mô hình fit trên toàn bộ train. `worth_fn` dựng dự đoán worthwhile từ
    (thứ bậc, Ridge) cho từng lô trước khi lấy trung bình.
    """
    test_indices = split.test
    n_rows, n_test, n_folds = len(full), len(test_indices), len(split.folds)
    ords, gains, worths = np.zeros((n_rows, 4)), np.zeros(n_rows), np.zeros(n_rows)
    t_ord, t_g, t_w = np.zeros((n_test, 4)), np.zeros(n_test), np.zeros(n_test)
    for ref, ev in split.fold_rows():
        sw = early_paper_weights(full.loc[ref, "id"].values)
        o, g, w = fit_predict_level1_block(
            x_mat, ref, [ev, test_indices], full.loc[ref, "Label"].values, sw, params
        )
        ords[ev], gains[ev], worths[ev] = o[0], g[0], worth_fn(o[0], w[0])
        t_ord += o[1] / n_folds
        t_g += g[1] / n_folds
        t_w += worth_fn(o[1], w[1]) / n_folds

    sw_full = early_paper_weights(full.loc[split.train, "id"].values)
    y_all = full.loc[split.train, "Label"].values
    o, g, w = fit_predict_level1_block(x_mat, split.train, [test_indices], y_all, sw_full, params)
    ords[test_indices] = 0.5 * t_ord + 0.5 * o[0]
    gains[test_indices] = 0.5 * t_g + 0.5 * g[0]
    worths[test_indices] = 0.5 * t_w + 0.5 * worth_fn(o[0], w[0])
    return ords, gains, worths


def combine_ordinal(
    ords: np.ndarray, gains: np.ndarray, worths: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(gain, worthwhile) gộp: TB của dự đoán thứ bậc và dự đoán Ridge tương ứng."""
    return 0.5 * ords.mean(axis=1) + 0.5 * gains, 0.5 * ords[:, 0] + 0.5 * worths
