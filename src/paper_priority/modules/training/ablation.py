"""Phân tích thêm khi bật PAPER_PRIORITY_ANALYSIS (REPORT §5.1–5.2); không đổi bài nộp.

- Ablation bỏ từng nhóm đặc trưng: bỏ cột của nhóm khỏi ma trận meta, fit lại Level-2 trên đúng các fold
  3x5 của pipeline (khối Level-1 giữ nguyên), so với mô hình đủ cột theo từng fold bằng t-test hiệu chỉnh
  Nadeau–Bengio. Mỗi fold chấm phần pool id >= 713: AUC(y>1) và điểm cuộc thi với `keep` áp theo
  phân vị của fold (như trên Test.csv), cùng (beta, keep) đã hiệu chỉnh của mô hình đủ cột.
- Nested đúng thủ tục chọn ngưỡng và OOF của pool (đầu vào của `scripts/subgroup_diagnostics.py`).
- OOF của các bài train ngoài pool (id < 713): chúng không bao giờ được chấm hay dùng để chọn cấu hình, nên
  là mẫu kiểm lặp độc lập với mọi quyết định trên pool (`scripts/early_rows_check.py`).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from paper_priority.modules.evaluation import (
    compute_competition_metric,
    corrected_resampled_ttest,
    cutoff_priority,
    evaluate_private_splits,
    run_nested_cutoff_procedure,
)
from paper_priority.modules.featurize import CROSS_FEATURE_NAMES
from paper_priority.shared.config import COMPARE_ONLY, SEED
from paper_priority.shared.logger import get_logger

from .embedding_blocks import BLOCK_DIM
from .finetuned_block import FT_BLOCK_DIM
from .level2 import BLEND_WEIGHTS, LEVEL2_MODELS, fit_level2_fold

log = get_logger(__name__)

# bố cục ma trận meta (stacking ghép theo đúng thứ tự này): Level-1, chéo theo fold, k-NN embedding,
# khối bổ sung, khối encoder fine-tune, metadata tĩnh (cuối, ngoài phần core của stacker tuyến tính)
L1_DIM, EKNN_DIM, STATIC_DIM = 14, 7, 8
# cột Level-1: TF-IDF ord(4) + g + w, embedding ord(4) + g + w, joint g + w
L1_GROUPS = {"tfidf": range(0, 6), "embeddings": range(6, 12), "joint": range(12, L1_DIM)}
CROSS_GROUP_PREFIXES = {
    "rules": ("rule_",),
    "clusters": ("km12_", "km25_", "agg15_"),
    "tfidf": ("sim_lbl", "knn_text_"),  # k-NN trên cosine TF-IDF
    "authors": ("auth_", "coauth_", "num_authors", "norm_auth_"),
    "venue_session": ("venue_", "vy_", "doi_vol_", "id_knn_", "subvenue_", "doi_chap_"),
}
JOINT_GROUP = "joint"  # bỏ nhóm này thì bỏ luôn phần trộn trực tiếp của khối joint
FULL_MODEL = "none"


@dataclass(frozen=True)
class RepeatMeta:
    """Đầu vào Level-2 của một lần lặp CV: ma trận meta, OOF khối joint và 5 fold (chỉ số vào train)."""

    x_meta: np.ndarray
    jt_g: np.ndarray
    jt_w: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class AblationSetup:
    """Dữ liệu chung: bảng full, chỉ số train và pool, số cột core, cờ frontmatter, (beta, keep)."""

    full: pd.DataFrame
    train_idx: np.ndarray
    pool_idx: np.ndarray
    core_dim: int
    is_frontmatter: np.ndarray
    cutoff: tuple[float, float]


def feature_groups(extra_keys: list[str], ft_keys: Sequence[str] = ()) -> dict[str, np.ndarray]:
    """Chỉ số cột của từng nhóm trong ma trận meta, theo đúng thứ tự ghép của stacking."""
    groups = {name: list(cols) for name, cols in L1_GROUPS.items()}
    offset = L1_DIM
    for j, name in enumerate(CROSS_FEATURE_NAMES):
        group = next((g for g, pre in CROSS_GROUP_PREFIXES.items() if name.startswith(pre)), None)
        if group is None:
            raise KeyError(f"cross feature {name!r} has no ablation group")
        groups.setdefault(group, []).append(offset + j)
    offset += len(CROSS_FEATURE_NAMES)
    groups["embeddings"] += range(offset, offset + EKNN_DIM)
    offset += EKNN_DIM
    blocks = [
        *((f"extra:{k}", BLOCK_DIM) for k in extra_keys),
        *((f"extra:{k}", FT_BLOCK_DIM) for k in ft_keys),
        ("static", STATIC_DIM),
    ]
    for name, dim in blocks:
        groups[name] = list(range(offset, offset + dim))
        offset += dim
    return {name: np.array(cols, dtype=int) for name, cols in groups.items()}


def _repeat_oof(
    setup: AblationSetup, rep_idx: int, rep: RepeatMeta, drop: np.ndarray, drop_joint: bool
) -> tuple[np.ndarray, np.ndarray]:
    """OOF (g, w) đã trộn của một lần lặp khi bỏ các cột `drop` (seed Level-2 như pipeline)."""
    kept = np.setdiff1d(np.arange(rep.x_meta.shape[1]), drop)
    x, core_dim = rep.x_meta[:, kept], int(np.sum(kept < setup.core_dim))
    preds = {m: (np.zeros(len(setup.full)), np.zeros(len(setup.full))) for m in LEVEL2_MODELS}
    for fi, (tr_i, va_i) in enumerate(rep.folds):
        ev = setup.train_idx[va_i]
        out = fit_level2_fold(
            x, core_dim, setup.full, setup.train_idx[tr_i], [ev], seed=SEED + rep_idx * 10 + fi
        )
        for m in LEVEL2_MODELS:
            preds[m][0][ev], preds[m][1][ev] = out[m][0]
    weights = {k: v for k, v in BLEND_WEIGHTS.items() if not (drop_joint and k == "jt")}
    total = sum(weights.values()) if drop_joint else 1.0
    sources = {"jt": (rep.jt_g, rep.jt_w), **preds}
    g = sum(weights[k] / total * sources[k][0] for k in weights)
    w = sum(weights[k] / total * sources[k][1] for k in weights)
    return g, w


def _fold_metrics(
    setup: AblationSetup, rep: RepeatMeta, g: np.ndarray, w: np.ndarray
) -> list[tuple[float, float]]:
    """(AUC(y>1), điểm cuộc thi) trên phần pool của từng fold; NaN AUC khi fold thiếu một lớp."""
    in_pool = np.zeros(len(setup.full), dtype=bool)
    in_pool[setup.pool_idx] = True
    y, ids = setup.full["Label"].to_numpy(dtype=float), setup.full["id"].to_numpy()
    out = []
    for _, va_i in rep.folds:
        ev = setup.train_idx[va_i]
        ev = ev[in_pool[ev]]
        pos = y[ev] > 1
        auc = roc_auc_score(pos, w[ev]) if 0 < pos.sum() < len(ev) else np.nan
        prio = cutoff_priority(g[ev], w[ev], setup.is_frontmatter[ev], *setup.cutoff)
        out.append((float(auc), compute_competition_metric(y[ev], prio, ids[ev])[0]))
    return out


def _pool_metrics(setup: AblationSetup, g: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Trên cả pool với OOF trung bình các lần lặp: AUC, điểm và TB mô phỏng split 298 (như §5.2)."""
    p = setup.pool_idx
    y, ids = setup.full["Label"].to_numpy(dtype=float)[p], setup.full["id"].to_numpy()[p]
    prio = cutoff_priority(g[p], w[p], setup.is_frontmatter[p], *setup.cutoff)
    sim, _, _, _ = evaluate_private_splits(y, prio, ids)
    score = compute_competition_metric(y, prio, ids)[0]
    return {"auc": roc_auc_score(y > 1, w[p]), "score": score, "sim298": sim}


def _paired_test(folds_df: pd.DataFrame, group: str, col: str, sizes: tuple[int, int]) -> float:
    """p hiệu chỉnh của hiệu số theo fold (nhóm − đủ cột); NaN khi còn < 2 fold có giá trị."""
    key = ["repeat", "fold"]
    base = folds_df[folds_df["group"] == FULL_MODEL].set_index(key)[col]
    diffs = (folds_df[folds_df["group"] == group].set_index(key)[col] - base).dropna()
    return corrected_resampled_ttest(diffs.to_numpy(), *sizes)[1] if len(diffs) >= 2 else np.nan


def run_group_ablation(
    setup: AblationSetup, reps: list[RepeatMeta], groups: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(bảng tóm tắt: mỗi nhóm một dòng, Δ so với đủ cột + p hiệu chỉnh; bảng chỉ số theo fold)."""
    n_cols = reps[0].x_meta.shape[1]
    outside = [g for g, c in groups.items() if c.size and (c.min() < 0 or c.max() >= n_cols)]
    if outside:
        raise ValueError(f"group columns outside the {n_cols}-column meta matrix: {outside}")
    variants = {FULL_MODEL: np.array([], dtype=int), **groups}
    fold_rows, rows = [], []
    for name, cols in variants.items():
        avg_g, avg_w = np.zeros(len(setup.full)), np.zeros(len(setup.full))
        for r, rep in enumerate(reps):
            g, w = _repeat_oof(setup, r, rep, cols, name == JOINT_GROUP)
            avg_g, avg_w = avg_g + g / len(reps), avg_w + w / len(reps)
            for f, (auc, score) in enumerate(_fold_metrics(setup, rep, g, w)):
                fold_rows.append(
                    {"group": name, "repeat": r, "fold": f, "auc": auc, "score": score}
                )
        rows.append({"group": name, "n_cols": len(cols), **_pool_metrics(setup, avg_g, avg_w)})
    folds_df, summary = pd.DataFrame(fold_rows), pd.DataFrame(rows)
    tr_i, va_i = reps[0].folds[0]
    sizes = (len(tr_i), len(va_i))  # n_train, n_test của hiệu chỉnh (fold đều cỡ)
    for col in ("auc", "score", "sim298"):
        summary[f"delta_{col}"] = summary[col] - summary.loc[0, col]
    fold_mean = folds_df.groupby("group", sort=False)["score"].mean()
    summary["delta_fold_score"] = summary["group"].map(fold_mean) - fold_mean[FULL_MODEL]
    for col in ("auc", "score"):
        summary[f"p_{col}"] = [
            np.nan if g == FULL_MODEL else _paired_test(folds_df, g, col, sizes)
            for g in summary["group"]
        ]
    return summary.round(4), folds_df.round(4)


def _fold_fingerprints(setup: AblationSetup, reps: list[RepeatMeta]) -> dict[str, str]:
    """Nhận diện từng fold theo id, nhãn, thứ tự hàng và phần đánh giá thuộc pool."""
    train = setup.full.iloc[setup.train_idx]
    rows = list(zip(train["id"].to_list(), train["Label"].to_list(), strict=True))
    in_pool = np.isin(setup.train_idx, setup.pool_idx)
    fingerprints = {}
    for r, rep in enumerate(reps):
        for f, (ref, ev) in enumerate(rep.folds):
            split = ([rows[i] for i in ref], [rows[i] for i in ev], in_pool[ev].tolist())
            fingerprints[f"{r}:{f}"] = sha256(json.dumps(split).encode()).hexdigest()
    return fingerprints


def run_analysis(
    setup: AblationSetup,
    reps: list[RepeatMeta],
    ens: tuple[np.ndarray, np.ndarray],
    groups: dict[str, np.ndarray],
    tables_dir: str,
) -> None:
    """Nested đúng thủ tục, OOF của pool và của bài ngoài pool (đủ chữ số, không nhãn) và ablation theo
    nhóm vào `tables_dir`."""
    p, (g, w) = setup.pool_idx, ens
    pool = setup.full.iloc[p]
    y, ids, fm = pool["Label"].to_numpy(dtype=float), pool["id"].to_numpy(), setup.is_frontmatter[p]
    strat = pool["venue"] + "_" + pool["Label"].astype(int).astype(str)
    s, q, r, sim, sim_std, chosen = run_nested_cutoff_procedure(y, ids, g[p], w[p], fm, strat)
    log.info(
        f"Nested cutoff procedure (grid + 298-sim criterion, keep per fold): {s:.4f} "
        f"(Q={q:.4f}, R={r:.4f}) | Private-298 Sim={sim:.4f} ± {sim_std:.4f} | (beta, keep) {chosen}"
    )
    beta, keep = setup.cutoff
    meta = {"seed": SEED, "beta": beta, "keep": keep, "nested_procedure": [s, q, r, sim, sim_std]}
    meta["nested_choices"] = [list(c) for c in chosen]
    meta["fold_fingerprints"] = _fold_fingerprints(setup, reps)
    prio = cutoff_priority(g[p], w[p], fm, beta, keep)
    pd.DataFrame(
        {
            "id": ids,
            "pred_gain": g[p],
            "pred_worth": w[p],
            "sel_score": beta * g[p] + (1.0 - beta) * w[p],
            "is_frontmatter": fm.astype(int),
            "kept": (prio > 0).astype(int),
        }
    ).to_csv(Path(tables_dir) / "oof_pool.csv", index=False)
    early = np.setdiff1d(setup.train_idx, p)  # bài train ngoài pool: có OOF, chưa bao giờ được chấm
    pd.DataFrame(
        {"id": setup.full["id"].to_numpy()[early], "pred_gain": g[early], "pred_worth": w[early]}
    ).to_csv(Path(tables_dir) / "oof_early.csv", index=False)
    summary, folds = run_group_ablation(setup, reps, {} if COMPARE_ONLY else groups)
    summary.to_csv(Path(tables_dir) / "ablation_groups.csv", index=False)
    folds.to_csv(Path(tables_dir) / "ablation_folds.csv", index=False)
    Path(tables_dir, "analysis_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    log.info("\n--- Leave-one-group-out ablation (Level-2 refit, 3x5 folds, corrected t-test) ---")
    log.info(summary.to_string(index=False))
