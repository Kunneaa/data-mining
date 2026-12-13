"""Tầng trộn của lời giải Package V2 (nhánh Git `teammate-package`, src/ensemble_v2.py), chỉ giữ đường đã nộp.

Đầu vào là dự đoán (gain, worthwhile) của các mô hình thành viên, OOF ở hàng train và TB fold ở hàng test;
các mô hình đó được huấn luyện ngoài pipeline (GPU). Trọng số, hiệu chỉnh và stacking fit trên pool
id >= 713 của bốn fold còn lại. Bản gốc chọn `clean_blend` cho cả hai đầu ra; ở đây lựa chọn đó là hằng số.

Điểm OOF chỉ để sàng lọc: không bài nào nhận dự đoán của mô hình lấy chính nó làm hàng train, nhưng nhãn của
nó vẫn đi vào gián tiếp. Đặc trưng theo nhãn (phiên liền kề, tác giả, cụm, meta TF-IDF) của hàng train được
tính từ mọi fold khác, và tầng trộn fit trên OOF của các mô hình đã thấy fold đang chấm. Hàng test không bị.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression, Ridge

from paper_priority.modules.datasets import TARGET_MIN_ID

N_FOLDS = 5
EVAL_SPLIT = 298  # cỡ nửa Public/Private: co hạng kỳ vọng khi chọn số bài
SIMPLEX_L2 = 2.5e-3
WORTH_MIX, GAIN_MIX = (
    0.55,
    0.70,
)  # phần hiệu chỉnh của simplex trong clean_blend; còn lại là stacking
EPS = 1e-6
MAX_SWEEPS = 8

Pair = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Stacked:
    """Đầu ra của tầng trộn: `rank_g` (simplex thô) để xếp hạng, (gain, worth) đã hiệu chỉnh để chọn bài."""

    rank_g: np.ndarray
    gain: np.ndarray
    worth: np.ndarray


@dataclass(frozen=True)
class PartnerPreds:
    """Dự đoán của các thành viên: ma trận (bài, mô hình) trong [0, 1] và metadata theo hàng."""

    train_ids: np.ndarray
    test_ids: np.ndarray
    fold: np.ndarray
    train_is_proc: np.ndarray
    test_is_proc: np.ndarray
    oof_g: np.ndarray
    oof_u: np.ndarray
    test_g: np.ndarray
    test_u: np.ndarray


def _fit_simplex(preds: np.ndarray, loss: Callable[[np.ndarray], float]) -> np.ndarray:
    """Trọng số không âm, tổng 1, tối thiểu `loss(preds @ w)` + phạt L2 về trọng số đều."""
    n_models = preds.shape[1]
    uniform = np.ones(n_models) / n_models
    res = minimize(
        lambda w: float(loss(preds @ w) + SIMPLEX_L2 * np.sum((w - uniform) ** 2)),
        uniform,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    w = np.maximum(res.x, 0.0)
    return w / w.sum()


def _gain_weights(preds: np.ndarray, gain: np.ndarray) -> np.ndarray:
    return _fit_simplex(preds, lambda p: np.mean((p - gain) ** 2))


def _worth_weights(preds: np.ndarray, worth: np.ndarray) -> np.ndarray:
    def log_loss(p: np.ndarray) -> float:
        p = np.clip(p, EPS, 1.0 - EPS)
        return -np.mean(worth * np.log(p) + (1.0 - worth) * np.log(1.0 - p))

    return _fit_simplex(np.clip(preds, EPS, 1.0 - EPS), log_loss)


def _calibrate_worth(u_fit: np.ndarray, worth: np.ndarray, u_eval: np.ndarray) -> np.ndarray:
    """Hiệu chỉnh Platt trên logit."""
    z_fit, z_eval = (logit(np.clip(u, 1e-5, 1.0 - 1e-5)).reshape(-1, 1) for u in (u_fit, u_eval))
    model = LogisticRegression(C=10.0, max_iter=500).fit(z_fit, worth)
    return model.predict_proba(z_eval)[:, 1]


def _calibrate_gain(g_fit: np.ndarray, gain: np.ndarray, g_eval: np.ndarray) -> np.ndarray:
    """Kéo giãn logistic hai tham số, đơn điệu tăng."""
    z_fit, z_eval = (logit(np.clip(g, 1e-4, 1.0 - 1e-4)) for g in (g_fit, g_eval))
    res = minimize(
        lambda ab: float(np.mean((expit(ab[0] * z_fit + ab[1]) - gain) ** 2)),
        [1.15, 0.0],
        method="Nelder-Mead",
    )
    slope, bias = res.x
    return expit(max(slope, 0.5) * z_eval + bias)


def _expected_score(g: np.ndarray, u: np.ndarray, mask: np.ndarray, scale: float) -> float:
    """Điểm kỳ vọng cắm trực tiếp của tập `mask`, xếp theo g giảm dần; `scale` co hạng về nửa 298 bài."""
    total_u, n_sel = float(np.sum(u)), int(np.sum(mask))
    if n_sel == 0 or total_u <= 1e-12:
        return 0.0
    g_sel = g[mask]
    weights = 1.0 / np.log2(np.arange(n_sel, dtype=np.float64) * scale + 2.0)
    q = float(np.sum(weights * g_sel[np.argsort(-g_sel)]) / np.sum(weights))
    r = float(np.sum(u[mask]) / total_u)
    return 2.0 * q * r / (q + r) if q > 0.0 and r > 0.0 else 0.0


def select_expected_best(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Tập bài được giữ: khởi tạo bằng lưới ngưỡng trên alpha·u + (1 − alpha)·g, rồi lần lượt đổi từng bài
    khi điểm kỳ vọng tăng."""
    scale = min(1.0, EVAL_SPLIT / max(len(g), 1))
    mask = u >= 0.4
    best = _expected_score(g, u, mask, scale)
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        sel = alpha * u + (1.0 - alpha) * g
        for thr in np.linspace(0.05, 0.80, 31):
            value = _expected_score(g, u, sel >= thr, scale)
            if value > best:
                best, mask = value, sel >= thr
    mask = mask.copy()
    for _ in range(MAX_SWEEPS):
        changed = False
        for i in np.argsort(0.6 * u + 0.4 * g):
            mask[i] = not mask[i]
            value = _expected_score(g, u, mask, scale)
            if value > best + 1e-10:
                best, changed = value, True
            else:
                mask[i] = not mask[i]
        if not changed:
            break
    return mask


def _priorities(rank_g: np.ndarray, g: np.ndarray, u: np.ndarray, is_proc: np.ndarray):
    """Chọn bằng (g, u) đã hiệu chỉnh, xếp bằng simplex chưa hiệu chỉnh; tập kỷ yếu bị loại."""
    proc = is_proc.astype(bool)
    mask = select_expected_best(np.where(proc, 0.0, g), np.where(proc, 0.0, u))
    return np.where(mask, np.maximum(rank_g * 10.0, EPS), 0.0)


def stack_predictions(preds: PartnerPreds, label: np.ndarray) -> tuple[Stacked, Stacked]:
    """Tầng trộn cho hàng train (OOF: mỗi fold chỉ dùng nhãn của pool ở bốn fold còn lại) và hàng test."""
    gain, worth = (label - 1.0) / 4.0, (label > 1).astype(int)
    pool = preds.train_ids >= TARGET_MIN_ID
    z_oof, z_test = (logit(np.clip(u, 1e-4, 1.0 - 1e-4)) for u in (preds.oof_u, preds.test_u))
    raw_g, raw_u, cal_g, cal_u, stk_g, stk_u = np.zeros((6, len(label)))
    test_stk_g, test_stk_u = np.zeros((2, len(preds.test_ids)))
    fold_wg, fold_wu = [], []
    for k in range(N_FOLDS):
        fit, ev = (preds.fold != k) & pool, preds.fold == k
        wg = _gain_weights(preds.oof_g[fit], gain[fit])
        wu = _worth_weights(preds.oof_u[fit], worth[fit])
        fold_wg.append(wg)
        fold_wu.append(wu)
        raw_g[ev], raw_u[ev] = preds.oof_g[ev] @ wg, preds.oof_u[ev] @ wu
        cal_g[ev] = _calibrate_gain(preds.oof_g[fit] @ wg, gain[fit], raw_g[ev])
        cal_u[ev] = _calibrate_worth(preds.oof_u[fit] @ wu, worth[fit], raw_u[ev])
        logistic = LogisticRegression(C=0.08, max_iter=1000).fit(z_oof[fit], worth[fit])
        stk_u[ev] = logistic.predict_proba(z_oof[ev])[:, 1]
        test_stk_u += logistic.predict_proba(z_test)[:, 1] / N_FOLDS
        ridge = Ridge(alpha=50.0, positive=True).fit(preds.oof_g[fit], gain[fit])
        stk_g[ev] = np.clip(ridge.predict(preds.oof_g[ev]), 0.0, 1.0)
        test_stk_g += np.clip(ridge.predict(preds.test_g), 0.0, 1.0) / N_FOLDS

    wg, wu = np.mean(fold_wg, axis=0), np.mean(fold_wu, axis=0)
    test_g, test_u = preds.test_g @ (wg / wg.sum()), preds.test_u @ (wu / wu.sum())
    test_cal_g = _calibrate_gain(raw_g[pool], gain[pool], test_g)
    test_cal_u = _calibrate_worth(raw_u[pool], worth[pool], test_u)

    def mix(cal: np.ndarray, stack: np.ndarray, weight: float) -> np.ndarray:
        return weight * cal + (1.0 - weight) * stack

    return (
        Stacked(raw_g, mix(cal_g, stk_g, GAIN_MIX), mix(cal_u, stk_u, WORTH_MIX)),
        Stacked(
            test_g, mix(test_cal_g, test_stk_g, GAIN_MIX), mix(test_cal_u, test_stk_u, WORTH_MIX)
        ),
    )


def partner_priorities(preds: PartnerPreds, label: np.ndarray) -> Pair:
    """(priority OOF của hàng train, 0 ngoài pool id >= 713; priority của hàng test)."""
    train, test = stack_predictions(preds, label)
    pool = preds.train_ids >= TARGET_MIN_ID
    oof = np.zeros(len(label))
    oof[pool] = _priorities(
        train.rank_g[pool], train.gain[pool], train.worth[pool], preds.train_is_proc[pool]
    )
    return oof, np.round(_priorities(test.rank_g, test.gain, test.worth, preds.test_is_proc), 6)
