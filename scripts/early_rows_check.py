"""Hiệu AUC(y>1) giữa các cấu hình có lặp lại trên nhóm bài sớm ngoài pool không? (REPORT §5.2.2)

713 bài train có id < 713 nằm ngoài pool chấm chính và tham gia fit với trọng số 0.7.
Phép so OOF này mang tính bổ trợ. Ma trận Level-2 dùng chung giữa các fold, và số liệu thử trên nhóm sớm
đã ảnh hưởng một số thiết kế sau F. Xem REPORT §5.1 và §5.2.2.

Mỗi --run là "<tên>=<thư mục báo cáo>" của một lần chạy PAPER_PRIORITY_ANALYSIS=1 (cần `tables/oof_pool.csv`
và `tables/oof_early.csv`; `reports` là lần chạy mặc định đã commit); cấu hình ghi trước là mốc của cấu hình
ghi sau. Với từng cặp và từng nhóm bài (pool, bài sớm, và từng venue có từ MIN_ROWS bài trong mỗi phần), in
và ghi `reports/tables/early_rows_check.csv`: AUC(y>1) của `pred_worth` ở hai cấu hình, hiệu, độ lệch chuẩn
bootstrap theo bài và tỷ lệ lượt bootstrap có hiệu <= 0.

Chỉ mô tả: bài sớm khác pool về venue, nên một hiệu không lặp lại là cờ vàng chứ chưa phải bác bỏ.

Chạy từ gốc repo (~1 phút; RUN_* là PAPER_PRIORITY_REPORTS_DIR của các lần chạy ANALYSIS tương ứng):
  uv run python scripts/early_rows_check.py --run v4=reports --run e5=RUN_e5 --run t2=RUN_t2 --run ft=RUN_ft
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from paper_priority.modules.datasets import TARGET_MIN_ID
from paper_priority.modules.preprocessing import load_and_clean_data
from paper_priority.shared.config import DATA_DIR, SEED, TABLES_DIR

N_BOOT, MIN_ROWS = 2000, 100  # số lượt bootstrap; venue ít bài hơn MIN_ROWS thì không tách riêng


def load_papers() -> pd.DataFrame:
    """Bài train theo id: venue, nhãn "đáng đọc" (y > 1) và phần (pool / early)."""
    d = Path(DATA_DIR)
    full, _ = load_and_clean_data(
        str(d / "train.csv"), str(d / "Test.csv"), str(d / "Submission.csv")
    )
    train = full[full["is_test"] == 0]
    return pd.DataFrame(
        {
            "venue": train["venue"].to_numpy(),
            "worth": (train["Label"].to_numpy(dtype=float) > 1).astype(int),
            "part": np.where(train["id"] >= TARGET_MIN_ID, "pool", "early"),
        },
        index=pd.Index(train["id"], name="id"),
    )


def load_run(spec: str, ids: pd.Index) -> tuple[str, np.ndarray]:
    """(tên, `pred_worth` OOF theo thứ tự `ids`) của một lần chạy ANALYSIS."""
    name, folder = spec.split("=", 1)
    tables = Path(folder) / "tables"
    oof = pd.concat(pd.read_csv(tables / f"oof_{part}.csv") for part in ("pool", "early"))
    worth = oof.set_index("id")["pred_worth"].reindex(ids)
    if len(oof) != len(ids) or worth.isna().any():
        raise SystemExit(f"{tables}: oof_pool.csv + oof_early.csv không khớp các bài train")
    return name, worth.to_numpy()


def paper_groups(papers: pd.DataFrame) -> dict[str, np.ndarray]:
    """Vị trí hàng của từng nhóm: mỗi phần, rồi từng venue đủ lớn trong phần đó."""
    out = {}
    for part in ("pool", "early"):
        in_part = (papers["part"] == part).to_numpy()
        out[part] = np.where(in_part)[0]
        for venue, n in papers.loc[in_part, "venue"].value_counts().sort_index().items():
            if n >= MIN_ROWS:
                out[f"{part}:{venue}"] = np.where(in_part & (papers["venue"] == venue).to_numpy())[
                    0
                ]
    return out


def compare(
    preds: dict[str, np.ndarray], worth: np.ndarray, groups: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Một dòng cho mỗi (cặp cấu hình, nhóm bài); cùng các mẫu bootstrap cho mọi cấu hình trong một nhóm."""
    rng = np.random.default_rng(SEED)
    auc, boot = {}, {}
    for label, idx in groups.items():
        y = worth[idx]
        draws = rng.integers(0, len(idx), size=(N_BOOT, len(idx)))
        draws = [b for b in draws if 0 < y[b].sum() < len(b)]  # mẫu chỉ có một lớp thì không có AUC
        for name, p in preds.items():
            auc[label, name] = roc_auc_score(y, p[idx])
            boot[label, name] = np.array([roc_auc_score(y[b], p[idx][b]) for b in draws])
    rows = []
    for cand, base in combinations(reversed(list(preds)), 2):
        for label, idx in groups.items():
            diff = boot[label, cand] - boot[label, base]
            rows.append(
                {
                    "pair": f"{cand} - {base}",
                    "rows": label,
                    "n": len(idx),
                    "auc_base": auc[label, base],
                    "auc_cand": auc[label, cand],
                    "diff": auc[label, cand] - auc[label, base],
                    "boot_sd": diff.std(),
                    "share_le_0": float(np.mean(diff <= 0)),
                }
            )
    return pd.DataFrame(rows).round(4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="<tên>=<thư mục báo cáo>")
    args = ap.parse_args()
    papers = load_papers()
    preds = dict(load_run(spec, papers.index) for spec in args.run)
    table = compare(preds, papers["worth"].to_numpy(), paper_groups(papers))
    out = Path(TABLES_DIR) / "early_rows_check.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
