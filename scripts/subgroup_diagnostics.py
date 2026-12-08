"""Chẩn đoán theo nhóm con và theo venue từ OOF của pool id >= 713 (REPORT §5.3).

Đọc `oof_pool.csv` + `analysis_meta.json` (pipeline ghi khi chạy với PAPER_PRIORITY_ANALYSIS=1) và nhãn
từ data/raw; ghi 5 bảng vào cùng thư mục bảng (PAPER_PRIORITY_REPORTS_DIR/tables):
- label_levels.csv: theo từng mức nhãn 1..5 — số bài, tỷ lệ được giữ, P(y>1) dự đoán trung bình, và AUC tách
  mức đó khỏi nhãn 1 (lỗi loại bài dồn vào ranh giới nhãn nào).
- exclusion_oracle.csv: điểm cuộc thi trên cả pool khi quyết định giữ/loại đúng nhãn ở ranh giới 1↔2
  (nhãn 1 loại, nhãn 2 giữ, còn lại như bài nộp) và khi đúng hết (giữ đúng các bài y > 1); thứ tự giữ nguyên.
- subgroups.csv: theo venue, năm, độ dài tiêu đề, có tác giả — AUC(y>1), điểm cuộc thi trong nhóm,
  số bài đáng đọc bị loại, số bài nhãn 1 được giữ.
- venue_calibration.csv: venue còn thông tin về "đáng đọc" khi đã biết điểm chọn không (LR test), và
  cộng offset / offset + độ dốc theo venue rồi giữ cùng tỷ lệ keep, ước lượng cross-fit 5 phần x 3 seed
  (với điểm đã hiệu chỉnh, một ngưỡng chung là tối ưu cho metric kiểu F — Lipton et al. 2014).
- venue_models.csv: điều kiện của Daumé III (2007) cho tăng cường đặc trưng — TF-IDF tiêu đề + LR gộp /
  riêng từng venue / tăng cường [x, x·1(venue)], AUC OOF trong từng venue (3 seed).
Chạy từ gốc repo (~6 s):  uv run python scripts/subgroup_diagnostics.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import chi2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.evaluation import compute_competition_metric
from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.shared.config import DATA_DIR, TABLES_DIR

SEEDS = (42, 43, 44)


def load_pool() -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """(pool đã ghép nhãn + metadata, meta của lần chạy, bảng train đầy đủ)."""
    d = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(d / "train.csv"), str(d / "Test.csv"), str(d / "Submission.csv")
    )
    train = full[full["is_test"] == 0].reset_index(drop=True)
    oof = pd.read_csv(Path(TABLES_DIR) / "oof_pool.csv")
    meta = json.loads((Path(TABLES_DIR) / "analysis_meta.json").read_text())
    pool = oof.merge(train[["id", "venue", "year", "Label", "clean_title", "authors"]], on="id")
    if len(pool) != len(oof) or len(pool) != int((train["id"] >= TARGET_MIN_ID).sum()):
        raise ValueError("oof_pool.csv does not match the id >= 713 pool of train.csv")
    return pool, meta, train


def priority(pool: pd.DataFrame, kept: np.ndarray) -> np.ndarray:
    """priority như pipeline: bài giữ xếp theo pred_gain, bài loại = 0."""
    g = pool["pred_gain"].to_numpy()
    return np.where(kept, np.clip(g - g.min() + 0.1, 0.001, 10.0), 0.0)


def subgroup_table(pool: pd.DataFrame) -> pd.DataFrame:
    """Chỉ số trong từng nhóm con với đúng OOF và ngưỡng của bài nộp."""
    words = pool["clean_title"].str.split().str.len()
    groups = {
        "venue": pool["venue"],
        "year": pd.cut(pool["year"], [0, 2018, 2021, 9999], labels=["2016-18", "2019-21", "2022+"]),
        "title words": pd.cut(words, [0, 5, 9, 14, 999], labels=["<=5", "6-9", "10-14", "15+"]),
        "has authors": np.where(pool["authors"].fillna("").str.strip().ne(""), "yes", "no"),
        "all": np.full(len(pool), "all"),
    }
    y, kept = pool["Label"].to_numpy(), pool["kept"].to_numpy() == 1
    prio, ids = priority(pool, kept), pool["id"].to_numpy()
    rows = []
    for gname, raw in groups.items():
        labels = np.asarray(raw).astype(str)
        for value in sorted(set(labels)):
            m = labels == value
            score, q, r = compute_competition_metric(y[m], prio[m], ids[m])
            pos = y[m] > 1
            auc = roc_auc_score(pos, pool["pred_worth"][m]) if 0 < pos.sum() < m.sum() else np.nan
            rows.append(
                {
                    "group": gname,
                    "value": value,
                    "n": int(m.sum()),
                    "worthwhile": pos.mean(),
                    "kept": kept[m].mean(),
                    "auc": auc,
                    "score": score,
                    "q": q,
                    "r": r,
                    "worthwhile_excluded": int((pos & ~kept[m]).sum()),
                    "label1_kept": int(((y[m] == 1) & kept[m]).sum()),
                }
            )
    return pd.DataFrame(rows).round(4)


def label_level_table(pool: pd.DataFrame) -> pd.DataFrame:
    """Theo mức nhãn: bài được giữ, P(y>1) dự đoán, và AUC của `pred_worth` giữa mức đó và nhãn 1."""
    y, kept = pool["Label"].to_numpy(), pool["kept"].to_numpy() == 1
    worth = pool["pred_worth"].to_numpy()
    rows = []
    for level in sorted(set(y)):
        m = y == level
        pair = m | (y == 1)
        rows.append(
            {
                "label": int(level),
                "n": int(m.sum()),
                "kept": kept[m].mean(),
                "mean_pred_worth": worth[m].mean(),
                "auc_vs_label1": roc_auc_score(y[pair] > 1, worth[pair]) if level > 1 else np.nan,
                "excluded": int((m & ~kept).sum()),
            }
        )
    return pd.DataFrame(rows).round(4)


def exclusion_oracle(pool: pd.DataFrame) -> pd.DataFrame:
    """Điểm khi sửa đúng quyết định giữ/loại ở ranh giới nhãn 1↔2, hoặc ở mọi bài; thứ tự theo `pred_gain`."""
    y, kept = pool["Label"].to_numpy(), pool["kept"].to_numpy() == 1
    ids = pool["id"].to_numpy()
    low = (y == 1) | (y == 2)
    policies = {
        "submitted": kept,
        "oracle 1 vs 2": np.where(low, y == 2, kept),
        "oracle exclusion": y > 1,
    }
    rows = []
    for name, keep in policies.items():
        score, q, r = compute_competition_metric(y, priority(pool, keep), ids)
        rows.append({"policy": name, "score": score, "q": q, "r": r, "kept": keep.mean()})
    return pd.DataFrame(rows).round(4)


def _loglik(x: np.ndarray, pos: np.ndarray) -> tuple[float, LogisticRegression]:
    m = LogisticRegression(C=np.inf, max_iter=10000).fit(x, pos)
    p = np.clip(m.predict_proba(x)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(pos * np.log(p) + (1 - pos) * np.log(1 - p))), m


def _score_with(pool: pd.DataFrame, selection: np.ndarray, keep: float) -> float:
    kept = (selection >= np.quantile(selection, 1.0 - keep)) & (pool["is_frontmatter"] == 0)
    return compute_competition_metric(
        pool["Label"].to_numpy(), priority(pool, kept.to_numpy()), pool["id"].to_numpy()
    )[0]


def _cross_fit_delta(pool: pd.DataFrame, x: np.ndarray, keep: float) -> list[float]:
    """Δ điểm khi chọn theo log-odds của LR(x) học cross-fit 5 phần, mỗi seed một giá trị."""
    pos = (pool["Label"] > 1).astype(int).to_numpy()
    strata = pool["venue"] + "_" + pd.Series(pos).astype(str)
    base = _score_with(pool, pool["sel_score"].to_numpy(), keep)
    deltas = []
    for seed in SEEDS:
        adj = np.zeros(len(pool))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, strata):
            m = LogisticRegression(C=np.inf, max_iter=10000).fit(x[tr], pos[tr])
            adj[te] = m.decision_function(x[te])
        deltas.append(_score_with(pool, adj, keep) - base)
    return deltas


def venue_calibration(pool: pd.DataFrame, keep: float) -> pd.DataFrame:
    """LR test venue | điểm chọn, venue x điểm | venue + điểm; Δ cross-fit của offset và offset + độ dốc."""
    sel = pool["sel_score"].to_numpy()
    z = ((sel - sel.mean()) / sel.std())[:, None]
    dummies = pd.get_dummies(pool["venue"], drop_first=True, dtype=float)
    d = dummies.to_numpy()
    pos = (pool["Label"] > 1).astype(int).to_numpy()
    designs = {
        "score": z,
        "venue offset": np.hstack([z, d]),
        "venue offset + slope": np.hstack([z, d, z * d]),
    }
    fits = {k: _loglik(x, pos) for k, x in designs.items()}
    rows = []
    for name, ref in (("venue offset", "score"), ("venue offset + slope", "venue offset")):
        stat = 2 * (fits[name][0] - fits[ref][0])
        deltas = _cross_fit_delta(pool, designs[name], keep)
        rows.append(
            {
                "check": f"{name} | {ref}",
                "lr_stat": stat,
                "df": d.shape[1],
                "p": chi2.sf(stat, d.shape[1]),
                "delta_score_mean": np.mean(deltas),
                "delta_score_sd": np.std(deltas),
                "deltas_by_seed": " ".join(f"{x:+.4f}" for x in deltas),
            }
        )
    offsets = dict(zip(dummies.columns, fits["venue offset"][1].coef_[0][1:], strict=True))
    rows[0]["detail"] = (
        "log-odds vs "
        + sorted(pool["venue"].unique())[0]
        + ": "
        + ", ".join(f"{k} {v:+.3f}" for k, v in offsets.items())
    )
    return pd.DataFrame(rows).round(4)


def _probe_oof(train: pd.DataFrame, x: sp.csr_matrix, kind: str, seed: int) -> np.ndarray:
    """OOF log-odds của LR (C = 1) cho y > 1: một mô hình gộp, hoặc một mô hình mỗi venue."""
    y, venue = (train["Label"] > 1).astype(int).to_numpy(), train["venue"].to_numpy()
    wt = np.where(train["id"] >= TARGET_MIN_ID, 1.0, 0.7)
    strata = train["venue"] + "_" + pd.Series(y).astype(str)
    pred = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, strata):
        parts = (
            [(a, b)]
            if kind != "venue-only"
            else [(a[venue[a] == v], b[venue[b] == v]) for v in set(venue[b])]
        )
        for ta, tb in parts:
            m = LogisticRegression(C=1.0, max_iter=5000).fit(x[ta], y[ta], sample_weight=wt[ta])
            pred[tb] = m.decision_function(x[tb])
    return pred


def venue_models(train: pd.DataFrame) -> pd.DataFrame:
    """AUC OOF trong từng venue (pool id >= 713) của 3 cách dùng venue, trung bình 3 seed."""
    x = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(
        train["clean_title"]
    )
    v = sp.csr_matrix(pd.get_dummies(train["venue"], dtype=float).to_numpy())
    designs = {
        "pooled": sp.hstack([x, v]).tocsr(),
        "venue-only": x.tocsr(),
        "augmented": sp.hstack([x, v] + [x.multiply(v[:, [j]]) for j in range(v.shape[1])]).tocsr(),
    }
    pool = (train["id"] >= TARGET_MIN_ID).to_numpy()
    y, venue = (train["Label"] > 1).to_numpy(), train["venue"].to_numpy()
    rows = []
    for kind, xd in designs.items():
        preds = [_probe_oof(train, xd, kind, seed) for seed in SEEDS]
        row = {"model": kind}
        for ven in sorted(set(venue[pool])):
            m = pool & (venue == ven)
            row[ven] = np.mean([roc_auc_score(y[m], p[m]) for p in preds])
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def main() -> None:
    pool, meta, train = load_pool()
    out = Path(TABLES_DIR)
    tables = {
        "subgroups.csv": subgroup_table(pool),
        "label_levels.csv": label_level_table(pool),
        "exclusion_oracle.csv": exclusion_oracle(pool),
        "venue_calibration.csv": venue_calibration(pool, meta["keep"]),
        "venue_models.csv": venue_models(train),
    }
    for name, table in tables.items():
        table.to_csv(out / name, index=False)
        print(f"--- {name} (seed {meta['seed']}, beta {meta['beta']}, keep {meta['keep']})")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
