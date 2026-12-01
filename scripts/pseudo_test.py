"""Pseudo-test: giấu nhãn 1/n pool id >= 713 (phân tầng venue + nhãn), bỏ Test.csv thật, chạy cả pipeline
như khi nộp bài rồi chấm metric cuộc thi trên phần giấu (REPORT §5.2.4).

Chấm cả đường code nộp bài trên dữ liệu chưa thấy, và đo được thay đổi chỉ chạm hàng test: khi đó hàng
train, mô hình Level-2 và bước hiệu chỉnh không đổi nên OOF CV ra y hệt, còn pseudo-test thấy khác biệt.

Chạy từ gốc repo, mỗi lần một thư mục output riêng (seed của pipeline cũng là seed chia pseudo-test):
  PAPER_PRIORITY_SEED=42 PAPER_PRIORITY_ARTIFACTS_DIR=$(mktemp -d) PAPER_PRIORITY_REPORTS_DIR=$(mktemp -d) \\
  uv run python scripts/pseudo_test.py --fold 0 --folds 4
In một dòng JSON: score, Q, R của metric cuộc thi, AUC(y>1) của priority, số bài giữ.
Cache embedding tham chiếu `artifacts/title_embeddings_cache.npz` được lọc theo id rồi ghi vào
PAPER_PRIORITY_ARTIFACTS_DIR (cùng vector cho từng bài), nên biến này phải trỏ ra ngoài `artifacts/`.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.evaluation import compute_competition_metric
from paper_priority.modules.preprocessing import add_venue_year_positions, load_and_clean_data
from paper_priority.modules.training import run_cv_and_predict
from paper_priority.shared.config import ARTIFACTS_DIR, DATA_DIR, SEED

REFERENCE_CACHE = Path("artifacts") / "title_embeddings_cache.npz"


def hide_fold(full: pd.DataFrame, fold: int, n_folds: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Bỏ hàng test thật; giấu nhãn fold `fold` của pool id >= 713 (thành hàng test). Trả (bảng, nhãn thật)."""
    full = full[full["is_test"] == 0].reset_index(drop=True)
    add_venue_year_positions(full)
    pool = np.where(full["id"] >= TARGET_MIN_ID)[0]
    strat = full.loc[pool, "venue"] + "_" + full.loc[pool, "Label"].astype(int).astype(str)
    splits = StratifiedKFold(n_folds, shuffle=True, random_state=SEED).split(pool, strat)
    hidden = pool[list(splits)[fold][1]]
    y_true = full.loc[hidden, "Label"].to_numpy(dtype=float)
    full.loc[hidden, "Label"] = np.nan
    full.loc[hidden, "is_test"] = 1
    return full, y_true


def write_filtered_cache(full: pd.DataFrame) -> None:
    """Cache embedding cho đúng các id (theo thứ tự) của bảng mới, từ cache tham chiếu của repo."""
    out = Path(ARTIFACTS_DIR)
    if out.resolve() == REFERENCE_CACHE.parent.resolve():
        raise SystemExit(
            "PAPER_PRIORITY_ARTIFACTS_DIR must point outside artifacts/ (e.g. $(mktemp -d))"
        )
    cache = np.load(REFERENCE_CACHE)
    pos = {int(i): k for k, i in enumerate(cache["ids"])}
    take = np.array([pos[int(i)] for i in full["id"]])
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / REFERENCE_CACHE.name,
        ids=full["id"].to_numpy(),
        emb_minilm=cache["emb_minilm"][take],
        emb_bge=cache["emb_bge"][take],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()
    data = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(data / "train.csv"), str(data / "Test.csv"), str(data / "Submission.csv")
    )
    full, y_true = hide_fold(full, args.fold, args.folds)
    write_filtered_cache(full)
    ids = full.loc[full["is_test"] == 1, "id"].to_numpy()
    t0 = time.time()
    run_cv_and_predict(full, pd.DataFrame({"id": ids, "priority": 0.0}))
    sub = pd.read_csv(Path(ARTIFACTS_DIR) / "submission.csv").set_index("id")["priority"]
    prio = sub.loc[ids].to_numpy()
    score, q, r = compute_competition_metric(y_true, prio, ids)
    result = {
        "seed": SEED,
        "fold": args.fold,
        "n_hidden": len(ids),
        "score": score,
        "q": q,
        "r": r,
        "auc_prio": roc_auc_score(y_true > 1, prio),
        "kept": int((prio > 0).sum()),
        "sec": round(time.time() - t0, 1),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
