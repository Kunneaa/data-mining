"""Chọn ngưỡng priority = 0 (lưới beta x keep theo mô phỏng split 298) và kiểm tra nested CV."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from paper_priority.shared.config import SEED, SELECT_EMS

from .metric import compute_competition_metric, evaluate_private_splits

BETA_GRID = (0.0, 0.25, 0.50)
KEEP_GRID = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64)


def ems_mask(g: np.ndarray, w: np.ndarray, is_fm: np.ndarray, beta: float) -> np.ndarray:
    """Bài được giữ theo kỳ vọng metric của chính lô (ADR-0010): xếp bài (trừ frontmatter) theo điểm
    chọn beta·g + (1 − beta)·w như `keep_mask`, rồi chọn số bài m làm lớn nhất
    2·Q̂·R̂ / (Q̂ + R̂), với Q̂ = trung bình có trọng số 1/log2(r+1) của g (xếp giảm dần) trong m bài và
    R̂ = tổng w của m bài / tổng w của lô. Xấp xỉ có chủ đích của `compute_competition_metric`: g thay
    nhãn trong Q (xếp theo g, không theo priority rồi lấy y) và w thay tỷ lệ y > 1 trong R; cắm trực
    tiếp, không lấy mẫu. Tổng w = 0 → mọi điểm bằng 0, giữ bài đầu. Hoà điểm → m nhỏ nhất."""
    eligible = np.flatnonzero(is_fm <= 0.5)
    order = eligible[np.argsort(-(beta * g + (1.0 - beta) * w)[eligible], kind="stable")]
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    total_w = float(w[eligible].sum())
    best_m, best_score = 1, -1.0
    for m in range(1, len(order) + 1):
        kept = order[:m]
        q_hat = float((disc[:m] * np.sort(g[kept])[::-1]).sum() / disc[:m].sum())
        r_hat = float(w[kept].sum()) / total_w if total_w > 0.0 else 0.0
        score = 2.0 * q_hat * r_hat / (q_hat + r_hat) if q_hat > 0.0 and r_hat > 0.0 else 0.0
        if score > best_score:
            best_m, best_score = m, score
    mask = np.zeros(len(g), dtype=bool)
    mask[order[:best_m]] = True
    return mask


def keep_mask(
    g: np.ndarray, w: np.ndarray, is_fm: np.ndarray, beta: float, keep: float
) -> np.ndarray:
    """Bài được giữ (priority > 0): tỷ lệ `keep` có điểm chọn beta·g + (1 − beta)·w cao nhất, trừ
    frontmatter. Ngưỡng là phân vị của chính lô đang xét, như khi áp lên Test.csv. Công tắc
    PAPER_PRIORITY_SELECT=ems bỏ `keep` và chọn số bài theo `ems_mask`."""
    if SELECT_EMS:
        return ems_mask(g, w, is_fm, beta)
    sel = beta * g + (1.0 - beta) * w
    thr = float(np.quantile(sel, 1.0 - keep))
    return (sel >= thr) & (is_fm <= 0.5)


def shifted_gain(g: np.ndarray, floor: float) -> np.ndarray:
    """g dời về dương (mốc `floor`) và kẹp vào [0.001, 10]: priority của bài được giữ."""
    return np.clip(g - floor + 0.1, 0.001, 10.0)


def cutoff_priority(
    g: np.ndarray,
    w: np.ndarray,
    is_fm: np.ndarray,
    beta: float,
    keep: float,
    *,
    g_floor: float | None = None,
) -> np.ndarray:
    """Priority của `keep_mask`: bài được giữ xếp theo g, bài còn lại 0.

    `g_floor` (mặc định g.min()) là mốc dời g về dương; dùng chung một mốc khi ghép nhiều lô để thứ
    tự gộp giữ đúng thứ tự g.
    """
    floor = g.min() if g_floor is None else g_floor
    return np.where(keep_mask(g, w, is_fm, beta, keep), shifted_gain(g, floor), 0.0)


def select_cutoff(
    y: np.ndarray, ids: np.ndarray, g: np.ndarray, w: np.ndarray, is_fm: np.ndarray
) -> tuple[float, float, float, float]:
    """(beta, keep, TB, độ lệch chuẩn) có TB điểm cao nhất trên 200 split 298 bài; hoà → ô đầu lưới."""
    best = (0.25, 0.56, -1.0, 0.0)
    keep_grid = KEEP_GRID[:1] if SELECT_EMS else KEEP_GRID  # EMS bỏ qua keep: một ô mỗi beta
    for beta in BETA_GRID:
        for keep in keep_grid:
            prio = cutoff_priority(g, w, is_fm, beta, keep)
            mean, std, _, _ = evaluate_private_splits(y, prio, ids)
            if mean > best[2]:
                best = (beta, keep, mean, std)
    return best


def run_nested_cutoff_procedure(
    y: np.ndarray,
    ids: np.ndarray,
    g: np.ndarray,
    w: np.ndarray,
    is_fm: np.ndarray,
    strat: pd.Series,
) -> tuple[float, float, float, float, float, list[tuple[float, float]]]:
    """Nested 5-fold của đúng thủ tục pipeline: `select_cutoff` trên 4 phần, giữ `keep` theo phân vị của
    phần còn lại (như trên Test.csv). Trả điểm, Q, R của các phần ghép lại, TB ± std split 298 và
    (beta, keep) chọn ở từng fold.
    """
    prio = np.zeros(len(y))
    chosen = []
    for tr_i, va_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(y, strat):
        beta, keep, _, _ = select_cutoff(y[tr_i], ids[tr_i], g[tr_i], w[tr_i], is_fm[tr_i])
        chosen.append((beta, keep))
        prio[va_i] = cutoff_priority(
            g[va_i], w[va_i], is_fm[va_i], beta, keep, g_floor=float(g.min())
        )
    score, q, r = compute_competition_metric(y, prio, ids)
    sim, sim_std, _, _ = evaluate_private_splits(y, prio, ids)
    return score, q, r, sim, sim_std, chosen


# lưới keep của bản nested cũ (chấm bằng điểm cuộc thi trên cả phần train, không mô phỏng split 298)
LEGACY_KEEP_GRID = np.arange(0.48, 0.70, 0.02)


def _legacy_select_cutoff(
    y: np.ndarray, ids: np.ndarray, g: np.ndarray, w: np.ndarray, is_fm: np.ndarray
) -> tuple[float, float]:
    """(beta, keep) có điểm cuộc thi cao nhất trên chính lô (y, ids); hoà → ô đầu lưới."""
    best_s, best = -1.0, (0.25, 0.56)
    for beta in BETA_GRID:
        for keep in LEGACY_KEEP_GRID:
            score, _, _ = compute_competition_metric(
                y, cutoff_priority(g, w, is_fm, beta, keep), ids
            )
            if score > best_s:
                best_s, best = score, (beta, float(keep))
    return best


def run_nested_threshold_eval(
    y_val: np.ndarray,
    val_ids: np.ndarray,
    g_val: np.ndarray,
    w_val: np.ndarray,
    is_fm_val: np.ndarray,
    strat_tgt: pd.Series,
) -> tuple[float, float, float]:
    """Bản nested 5-fold cũ (dòng "Nested 5-Fold" của log, golden giữ nguyên): chọn (beta, keep) trên
    4 phần bằng `_legacy_select_cutoff`, rồi áp ngưỡng TUYỆT ĐỐI của 4 phần đó lên phần còn lại.

    Khác thủ tục của pipeline (ngưỡng là phân vị của chính lô test) — bản đúng thủ tục là
    `run_nested_cutoff_procedure`.
    """
    prio = np.zeros(len(y_val))
    for tr_i, va_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(
        y_val, strat_tgt
    ):
        beta, keep = _legacy_select_cutoff(
            y_val[tr_i], val_ids[tr_i], g_val[tr_i], w_val[tr_i], is_fm_val[tr_i]
        )
        thr = float(np.quantile(beta * g_val[tr_i] + (1.0 - beta) * w_val[tr_i], 1.0 - keep))
        sel_va = beta * g_val[va_i] + (1.0 - beta) * w_val[va_i]
        # cùng một mốc dời cho mọi fold để thứ tự gộp toàn cục giữ đúng thứ tự của g_val
        prio[va_i] = np.where(
            (sel_va >= thr) & (is_fm_val[va_i] <= 0.5), shifted_gain(g_val[va_i], g_val.min()), 0.0
        )
    return compute_competition_metric(y_val, prio, val_ids)
