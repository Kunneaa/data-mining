"""Chọn ngưỡng priority = 0 trên pool id >= 713 và bảng chấm từng trụ cột (validation_summary.csv)."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, roc_auc_score

from paper_priority.modules.evaluation import (
    compute_competition_metric,
    cutoff_priority,
    evaluate_private_splits,
    run_nested_threshold_eval,
    select_cutoff,
    shifted_gain,
)
from paper_priority.modules.reporting import PoolPredictions
from paper_priority.shared.logger import get_logger

from .level2 import Pair

log = get_logger(__name__)


SCIENCE_CUTOFF = (0.0, 0.58)


def science_screen(
    pool: PoolPredictions, pool_idx: np.ndarray, worth: np.ndarray, science: np.ndarray
) -> np.ndarray:
    """Chỉ đổi điểm chọn bài. Giữ thứ tự theo gain và báo riêng kết quả OOF sau khi lọc."""
    screened = (worth + science) / 2
    priority = cutoff_priority(pool.g, screened[pool_idx], pool.is_fm, *SCIENCE_CUTOFF)
    score, q, r = compute_competition_metric(pool.y, priority, pool.ids)
    mean, sd, _, _ = evaluate_private_splits(pool.y, priority, pool.ids)
    log.info(
        f"Science OOF={score:.4f} (Q={q:.4f}, R={r:.4f}) | Private-298 Sim={mean:.4f} ± {sd:.4f}"
    )
    return screened


def _stage_row(pool: PoolPredictions, name: str, preds: Pair, apply_cutoff: bool) -> dict:
    """Chấm một trụ cột với cùng tập đánh giá và ngưỡng của mô hình chính."""
    g, w = preds
    prio = (
        cutoff_priority(g, w, pool.is_fm, pool.beta, pool.keep)
        if apply_cutoff
        else shifted_gain(g, g.min())
    )
    s_raw, q_raw, r_raw = compute_competition_metric(pool.y, prio, pool.ids)
    priv_m, priv_std, _, _ = evaluate_private_splits(pool.y, prio, pool.ids)
    auc_w = roc_auc_score((pool.y > 1).astype(int), w) if np.std(w) > 1e-9 else 0.5
    rmse_g = float(np.sqrt(mean_squared_error((pool.y - 1.0) / 4.0, g)))
    sp_corr = float(spearmanr(pool.y, g).statistic) if np.std(g) > 1e-9 else 0.0
    return {
        "model": name,
        "val_score_raw": round(s_raw, 4),
        "val_Q": round(q_raw, 4),
        "val_R": round(r_raw, 4),
        "priv_298_mean": round(priv_m, 4),
        "priv_298_std": round(priv_std, 4),
        "worth_roc_auc": round(auc_w, 4),
        "gain_rmse": round(rmse_g, 4),
        "spearman_r": round(sp_corr, 4),
    }


def calibrate(
    full: pd.DataFrame, pool_idx: np.ndarray, is_fm_val: np.ndarray, ens: Pair
) -> tuple[PoolPredictions, dict[str, tuple]]:
    """Chọn (beta, keep) trên pool (lưới + mô phỏng split 298); trả
    pool kèm ngưỡng và các số cho log: nested cũ, điểm cả pool, TB ± std split 298."""
    y_val = full.loc[pool_idx, "Label"].values
    val_ids = full.loc[pool_idx, "id"].values
    g_val, w_val = ens[0][pool_idx], ens[1][pool_idx]
    strat_pool = full.loc[pool_idx, "venue"] + "_" + y_val.astype(int).astype(str)
    nested = run_nested_threshold_eval(y_val, val_ids, g_val, w_val, is_fm_val, strat_pool)
    beta, keep, sim_mean, sim_std = select_cutoff(y_val, val_ids, g_val, w_val, is_fm_val)
    full_score = compute_competition_metric(
        y_val, cutoff_priority(g_val, w_val, is_fm_val, beta, keep), val_ids
    )
    scores = {"nested": nested, "full": full_score, "sim": (sim_mean, sim_std)}
    return PoolPredictions(y_val, val_ids, g_val, w_val, is_fm_val, beta, keep), scores


def log_scores(scores: dict[str, tuple], pool: PoolPredictions, elapsed: float) -> None:
    n_s, n_q, n_r = scores["nested"]
    f_s, f_q, f_r = scores["full"]
    sim_m, sim_std = scores["sim"]
    log.info("=" * 72)
    log.info(f"Pipeline finished in {elapsed:.2f}s")
    log.info(f"Nested 5-Fold Cutoff CV Score (id>=713): {n_s:.4f} (Q={n_q:.4f}, R={n_r:.4f})")
    log.info(f"Calibrated Private-Target Config: beta={pool.beta}, keep_ratio={pool.keep:.2f}")
    log.info(
        f"Full Val Score={f_s:.4f} (Q={f_q:.4f}, R={f_r:.4f}) | Private-298 Sim={sim_m:.4f} ± {sim_std:.4f}"
    )


def validation_summary(
    pool: PoolPredictions, acc: dict[str, Pair], extra_keys: list[str]
) -> pd.DataFrame:
    """Bảng chấm từng trụ cột trên pool, trước khi trộn với Package V2."""
    ens = (pool.g, pool.w)
    zeros = np.zeros(len(pool.y))
    stages = [
        ("Baseline_Recommend_All_Unranked", (zeros, zeros), False),
        ("Pillar2_Clustering_Only", acc["clust"], True),
        ("Pillar1_Association_Rules_Only", acc["rule"], True),
        ("Pillar3_4_TFIDF_Only", acc["tf"], True),
        ("Pillar3_4_Embeddings_Only", acc["em"], True),
        *[(f"Pillar3_4_{k}_Only", acc[k], True) for k in extra_keys],
        ("Level1_Joint_TFIDF_Emb", acc["jt"], True),
        ("Meta_HistGBDT", acc["hgb"], True),
        ("Meta_XGBoost", acc["xgb"], True),
        ("Meta_Linear_Stacker", acc["lin"], True),
        ("Final_Ensemble_No_Cutoff", ens, False),
        ("Final_Ensemble_Calibrated", ens, True),
    ]
    return pd.DataFrame([_stage_row(pool, name, pair, cut) for name, pair, cut in stages])
