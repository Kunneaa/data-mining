"""Chọn ngưỡng priority = 0 trên pool id >= 713 và bảng chấm từng trụ cột (validation_summary.csv)."""

from dataclasses import dataclass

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
from paper_priority.shared.config import KEEP_OVERRIDE, SELECT_EMS
from paper_priority.shared.logger import get_logger

log = get_logger(__name__)

Pair = tuple[np.ndarray, np.ndarray]  # (gain, worthwhile)


@dataclass(frozen=True)
class PoolEval:
    """Pool đánh giá (id >= 713) và ngưỡng đã chọn: chấm từng trụ cột của bảng validation_summary."""

    y: np.ndarray
    ids: np.ndarray
    is_fm: np.ndarray
    beta: float
    keep: float

    def stage_row(self, name: str, g: np.ndarray, w: np.ndarray, apply_cutoff: bool) -> dict:
        prio = (
            cutoff_priority(g, w, self.is_fm, self.beta, self.keep)
            if apply_cutoff
            else shifted_gain(g, g.min())
        )
        s_raw, q_raw, r_raw = compute_competition_metric(self.y, prio, self.ids)
        priv_m, priv_std, _, _ = evaluate_private_splits(self.y, prio, self.ids)
        auc_w = roc_auc_score((self.y > 1).astype(int), w) if np.std(w) > 1e-9 else 0.5
        rmse_g = float(np.sqrt(mean_squared_error((self.y - 1.0) / 4.0, g)))
        sp_corr = float(spearmanr(self.y, g).statistic) if np.std(g) > 1e-9 else 0.0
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
) -> tuple[PoolEval, dict[str, tuple]]:
    """Chọn (beta, keep) trên pool (lưới + mô phỏng split 298), áp PAPER_PRIORITY_KEEP nếu có; trả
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
    # PAPER_PRIORITY_KEEP: beta giữ như đã hiệu chỉnh, chỉ thay tỷ lệ giữ
    keep = KEEP_OVERRIDE if KEEP_OVERRIDE is not None else keep
    scores = {"nested": nested, "full": full_score, "sim": (sim_mean, sim_std)}
    return PoolEval(y_val, val_ids, is_fm_val, beta, keep), scores


def log_scores(scores: dict[str, tuple], pool: PoolEval, elapsed: float) -> None:
    n_s, n_q, n_r = scores["nested"]
    f_s, f_q, f_r = scores["full"]
    sim_m, sim_std = scores["sim"]
    log.info("=" * 72)
    log.info(f"Streamlined Data Mining Pipeline (v4) finished in {elapsed:.2f}s")
    log.info(f"Nested 5-Fold Cutoff CV Score (id>=713): {n_s:.4f} (Q={n_q:.4f}, R={n_r:.4f})")
    log.info(
        f"Calibrated Private-Target Config: beta={pool.beta}, keep_ratio={pool.keep:.2f}"
        + (" (keep from PAPER_PRIORITY_KEEP)" if KEEP_OVERRIDE is not None else "")
        + (" (PAPER_PRIORITY_SELECT=ems: keep unused)" if SELECT_EMS else "")
    )
    log.info(
        f"Full Val Score={f_s:.4f} (Q={f_q:.4f}, R={f_r:.4f}) | Private-298 Sim={sim_m:.4f} ± {sim_std:.4f}"
    )


def validation_summary(
    pool: PoolEval, acc: dict[str, Pair], ens: Pair, extra_keys: list[str]
) -> pd.DataFrame:
    """Bảng chấm từng trụ cột trên pool (hàng của `acc`/`ens` đã cắt về pool)."""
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
    return pd.DataFrame([pool.stage_row(name, g, w, cut) for name, (g, w), cut in stages])
