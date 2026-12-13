"""Level-2: ba bộ học trên đặc trưng meta (HistGBDT, XGBoost, tuyến tính) và trọng số trộn cuối."""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from paper_priority.shared.config import SEED

from .weights import early_paper_weights

Pair = tuple[np.ndarray, np.ndarray]  # (gain, worthwhile)
LEVEL2_MODELS = ("hgb", "xgb", "lin")
# trộn cuối: khối Level-1 joint + ba bộ học Level-2 (REPORT §4.3)
BLEND_WEIGHTS = {"jt": 0.10, "hgb": 0.20, "xgb": 0.25, "lin": 0.45}
HGB_PARAMS = {
    "max_iter": 100,
    "learning_rate": 0.04,
    "max_leaf_nodes": 10,
    "min_samples_leaf": 35,
    "l2_regularization": 8.0,
}
XGB_PARAMS = {
    "n_estimators": 180,
    "learning_rate": 0.03,
    "max_depth": 3,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 8.0,
    "n_jobs": 4,
}


def blend_level2(sources: dict[str, Pair], *, drop_joint: bool = False) -> Pair:
    """Trộn theo đúng thứ tự bản nộp. Khi bỏ joint trong ablation, chuẩn hoá lại ba trọng số."""
    weights = BLEND_WEIGHTS
    if drop_joint:
        weights = {name: BLEND_WEIGHTS[name] for name in LEVEL2_MODELS}
    total = sum(weights.values())

    def combine(part: int) -> np.ndarray:
        return sum((weight / total) * sources[name][part] for name, weight in weights.items())

    return combine(0), combine(1)


def fit_level2_fold(
    x_meta: np.ndarray,
    core_dim: int,
    full: pd.DataFrame,
    ref: np.ndarray,
    eval_sets: list[np.ndarray],
    *,
    seed: int,
) -> dict[str, list[Pair]]:
    """Fit mỗi bộ học một hồi quy gain + một phân loại worthwhile trên hàng `ref`; trả (g, w) mỗi tập.

    Bộ tuyến tính chỉ dùng `core_dim` cột đầu (đặc trưng diễn giải được, không có metadata tĩnh).
    """
    y_ref = full.loc[ref, "Label"].values
    sw = early_paper_weights(full.loc[ref, "id"].values)
    yr_g, yr_w = (y_ref - 1.0) / 4.0, (y_ref > 1).astype(int)
    x_ref, core_ref = x_meta[ref], x_meta[ref, :core_dim]
    h_r = HistGradientBoostingRegressor(**HGB_PARAMS, random_state=seed)
    h_c = HistGradientBoostingClassifier(**HGB_PARAMS, random_state=seed)
    x_r = xgb.XGBRegressor(**XGB_PARAMS, random_state=seed)
    x_c = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed, eval_metric="logloss")
    l_r = Ridge(alpha=50.0)
    l_c = LogisticRegression(C=0.4, max_iter=1000, random_state=SEED)
    for model, x_fit, y_fit in (
        (h_r, x_ref, yr_g),
        (h_c, x_ref, yr_w),
        (x_r, x_ref, yr_g),
        (x_c, x_ref, yr_w),
        (l_r, core_ref, yr_g),
        (l_c, core_ref, yr_w),
    ):
        model.fit(x_fit, y_fit, sample_weight=sw)
    return {
        "hgb": [(h_r.predict(x_meta[ev]), h_c.predict_proba(x_meta[ev])[:, 1]) for ev in eval_sets],
        "xgb": [(x_r.predict(x_meta[ev]), x_c.predict_proba(x_meta[ev])[:, 1]) for ev in eval_sets],
        "lin": [
            (l_r.predict(x_meta[ev, :core_dim]), l_c.predict_proba(x_meta[ev, :core_dim])[:, 1])
            for ev in eval_sets
        ],
    }
