"""Đầu ra cuối của stacking: bảng phân tích lỗi trên pool và Submission.csv."""

from pathlib import Path

import numpy as np
import pandas as pd

from paper_priority.shared.logger import get_logger

log = get_logger(__name__)

Pair = tuple[np.ndarray, np.ndarray]  # (gain, worthwhile)


def export_error_analysis(
    full: pd.DataFrame, pool_idx: np.ndarray, ens: Pair, kept: np.ndarray, path: Path
) -> None:
    """20 bài nhãn 1 điểm cao nhất được giữ + 20 bài nhãn 4–5 bị loại có gain dự đoán thấp nhất."""
    err_df = full.loc[pool_idx, ["id", "venue", "year", "title", "authors", "Label"]].copy()
    err_df["pred_gain"] = np.round(ens[0], 4)
    err_df["pred_worth"] = np.round(ens[1], 4)
    err_df["pred_priority"] = np.round(np.where(kept, ens[0], 0.0), 4)
    pd.concat(
        [
            err_df[err_df["Label"] == 1]
            .sort_values("pred_priority", ascending=False)
            .head(20)
            .assign(error_type="False_Positive_Label1_HighScore"),
            err_df[(err_df["Label"] >= 4) & (err_df["pred_priority"] == 0)]
            .sort_values("pred_gain", ascending=True)
            .head(20)
            .assign(error_type="False_Negative_Label45_Excluded"),
        ],
        ignore_index=True,
    ).to_csv(path, index=False)


def build_submission(
    sub_df: pd.DataFrame, test_ids: np.ndarray, g_t: np.ndarray, kept: np.ndarray
) -> pd.DataFrame:
    """Priority 1–10 theo gain cho bài được giữ (tách hoà bằng 1e-6), 0 cho bài còn lại."""
    priorities = np.zeros(len(test_ids), dtype=float)
    r_kept = g_t[kept]
    r_min, r_max = float(r_kept.min()), float(r_kept.max())
    priorities[kept] = np.round(1.0 + 9.0 * (r_kept - r_min) / max(1e-9, r_max - r_min), 6)

    pos = np.where(priorities > 0)[0]
    if len(np.unique(priorities[pos])) < len(pos):
        for eps_i, p_idx in enumerate(pos[np.argsort(priorities[pos])]):
            priorities[p_idx] = np.round(priorities[p_idx] + eps_i * 1e-6, 6)

    sub_out = sub_df[["id"]].copy()
    sub_out["priority"] = sub_out["id"].map(dict(zip(test_ids, priorities, strict=True)))
    prio = sub_out["priority"]
    if prio.isna().any() or not np.isfinite(prio).all() or (prio < 0).any():
        raise ValueError("Invalid priority values in Submission.csv")
    return sub_out


def log_submission(sub_out: pd.DataFrame, path: Path, n_frontmatter: int) -> None:
    prio = sub_out["priority"]
    pos = prio[prio > 0]
    log.info("\n--- Submission Verification ---")
    log.info(f"Saved: {path} ({len(sub_out)} rows)")
    log.info(f"Recommended (priority > 0): {len(pos)} / {len(sub_out)} ({(prio > 0).mean():.1%})")
    log.info(
        f"Excluded (priority == 0):   {(prio == 0).sum()} / {len(sub_out)} (incl. {n_frontmatter} frontmatter rows)"
    )
    log.info(f"Positive priority range:    [{pos.min():.6f}, {prio.max():.6f}]")
    log.info(f"Unique positive priorities: {pos.nunique()} / {len(pos)}")
