"""E[max] của các bộ 3 bài final trên một nửa 298 bài, mô phỏng ghép cặp trên pool id >= 713 (REPORT §5.2.2).

Kaggle lấy điểm Private tốt nhất trong (tối đa) 3 bài được chọn, nên một bộ được chấm bằng file tốt nhất của
nó. Mỗi --run là "<tên>=<thư mục báo cáo>[@keep]" của một lần chạy PAPER_PRIORITY_ANALYSIS=1 (cần
`tables/oof_pool.csv` và `tables/analysis_meta.json`); "@keep" thay tỷ lệ giữ đã hiệu chỉnh bằng một giá trị cố
định, beta giữ nguyên. Mỗi lượt: rút 596 bài của pool — theo tỷ lệ "đáng đọc" tự nhiên, hoặc đúng 65% bài y>1
(kịch bản test nhiều bài đáng đọc hơn pool) — mỗi file áp (beta, keep) của nó theo phân vị của 596 bài đó, rồi
mọi file được chấm trên cùng 298 bài đầu. In và ghi `reports/tables/final_set_sim.csv`: điểm của từng file và
E[max] của mọi bộ 3 có chứa file --must, ở hai kịch bản và trung bình của chúng.

Chỉ dùng OOF của pool: không dùng điểm Public. Chạy từ gốc repo (~3 phút):
  uv run python scripts/final_set_sim.py --must f42 --run v4=reports --run e5=RUN_e5 --run f42=RUN_f42 \\
      --run f43=RUN_f43 --run f42k64=RUN_f42@0.64
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from paper_priority.modules.evaluation import compute_competition_metric, cutoff_priority
from paper_priority.shared.config import DATA_DIR, SEED, TABLES_DIR

BATCH, HALF, N_DRAWS = 596, 298, 4000  # cỡ Test.csv, cỡ một nửa Public/Private, số lượt rút
SCENARIOS = {"natural": None, "worth65": 0.65}  # tỷ lệ bài y>1 trong 596 bài (None: như pool)
SET_SIZE = 3

File = tuple[pd.DataFrame, float, float]  # (OOF của pool, beta, keep)


def load_file(spec: str) -> tuple[str, File]:
    name, rest = spec.split("=", 1)
    folder, _, keep = rest.partition("@")
    tables = Path(folder) / "tables"
    meta = json.loads((tables / "analysis_meta.json").read_text())
    oof = pd.read_csv(tables / "oof_pool.csv")
    return name, (oof, meta["beta"], float(keep) if keep else meta["keep"])


def draw(rng: np.random.Generator, worth: np.ndarray, rate: float | None) -> np.ndarray:
    """596 chỉ số bài của pool theo thứ tự ngẫu nhiên; `rate` cố định tỷ lệ bài y>1."""
    if rate is None:
        return rng.choice(len(worth), size=BATCH, replace=False)
    n_pos = round(rate * BATCH)
    pos = rng.choice(np.where(worth)[0], n_pos, replace=False)
    neg = rng.choice(np.where(~worth)[0], BATCH - n_pos, replace=False)
    return rng.permutation(np.concatenate([pos, neg]))


def simulate(
    files: dict[str, File], labels: np.ndarray, ids: np.ndarray, rate: float | None
) -> dict[str, np.ndarray]:
    """Điểm của từng file trên cùng một nửa 298 bài, qua N_DRAWS lượt rút."""
    rng = np.random.default_rng(SEED)
    scores = {name: np.zeros(N_DRAWS) for name in files}
    cols = {
        name: tuple(oof[c].to_numpy() for c in ("pred_gain", "pred_worth", "is_frontmatter"))
        for name, (oof, _, _) in files.items()
    }
    for i in range(N_DRAWS):
        batch = draw(rng, labels > 1, rate)
        half = batch[:HALF]
        for name, (_, beta, keep) in files.items():
            g, w, fm = cols[name]
            prio = cutoff_priority(g[batch], w[batch], fm[batch], beta, keep)
            scores[name][i] = compute_competition_metric(labels[half], prio[:HALF], ids[half])[0]
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="<tên>=<thư mục báo cáo>[@keep]")
    ap.add_argument("--must", required=True, help="file phải có trong mọi bộ được xét")
    args = ap.parse_args()
    files = dict(load_file(spec) for spec in args.run)
    ids = next(iter(files.values()))[0]["id"].to_numpy()
    if any(not np.array_equal(oof["id"].to_numpy(), ids) for oof, _, _ in files.values()):
        raise SystemExit("oof_pool.csv của các lần chạy không cùng thứ tự id")
    train = pd.read_csv(Path(DATA_DIR) / "train.csv").set_index("id")
    labels = train.loc[ids, "Label"].to_numpy(dtype=float)

    scores = {key: simulate(files, labels, ids, rate) for key, rate in SCENARIOS.items()}
    members = [("file", (name,)) for name in files]
    members += [("set", c) for c in combinations(files, SET_SIZE) if args.must in c]
    rows = []
    for kind, names in members:
        row = {"kind": kind, "members": " + ".join(names)}
        for key in SCENARIOS:
            row[key] = np.max([scores[key][n] for n in names], axis=0).mean()
        rows.append(row | {"mean": np.mean([row[key] for key in SCENARIOS])})
    table = pd.DataFrame(rows).sort_values(["kind", "mean"], ascending=[True, False]).round(4)
    out = Path(TABLES_DIR) / "final_set_sim.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
