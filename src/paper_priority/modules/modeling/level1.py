"""Khối Level-1: LogisticRegression thứ bậc + Ridge trên một ma trận đặc trưng."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression, Ridge


@dataclass(frozen=True)
class Level1Params:
    """Siêu tham số một khối: C của LR thứ bậc, alpha của Ridge gain / worthwhile, seed của LR.

    `fit_ordinal=False`: chỉ một LR P(y > 1) ở cột 0, ba cột còn lại bằng 0.
    """

    c_ord: float
    alpha_g: float
    alpha_w: float
    seed: int
    fit_ordinal: bool = True


def fit_predict_level1_block(
    x_mat: np.ndarray | csr_matrix,
    ref_idx: np.ndarray,
    eval_list: list[np.ndarray],
    y_ref: np.ndarray,
    sw: np.ndarray,
    params: Level1Params,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Fit LR thứ bậc P(y > k) + Ridge gain/worthwhile trên `ref_idx`, dự đoán cho từng lô của `eval_list`."""
    yr_g = (y_ref - 1.0) / 4.0
    yr_w = (y_ref > 1).astype(float)
    x_ref = x_mat[ref_idx]

    ord_preds = [np.zeros((len(ev), 4)) for ev in eval_list]
    thresholds = [1, 2, 3, 4] if params.fit_ordinal else [1]
    for k_idx, k_thr in enumerate(thresholds):
        clf = LogisticRegression(C=params.c_ord, max_iter=1000, random_state=params.seed)
        clf.fit(x_ref, (y_ref > k_thr).astype(int), sample_weight=sw)
        for m_i, ev in enumerate(eval_list):
            ord_preds[m_i][:, k_idx] = clf.predict_proba(x_mat[ev])[:, 1]

    reg_g = Ridge(alpha=params.alpha_g).fit(x_ref, yr_g, sample_weight=sw)
    g_preds = [reg_g.predict(x_mat[ev]) for ev in eval_list]

    reg_w = Ridge(alpha=params.alpha_w).fit(x_ref, yr_w, sample_weight=sw)
    w_preds = [reg_w.predict(x_mat[ev]) for ev in eval_list]
    return ord_preds, g_preds, w_preds
