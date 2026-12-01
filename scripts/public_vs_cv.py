"""Điểm Public có khớp với điều CV hứa không? Mô phỏng ghép cặp trên pool id >= 713 (REPORT §5.2.2).

Mỗi --run là "<tên>=<thư mục báo cáo>:<điểm Public>" của một lần chạy PAPER_PRIORITY_ANALYSIS=1 (cần
`tables/oof_pool.csv` và `tables/analysis_meta.json`; `reports` là lần chạy mặc định đã commit). Mỗi lượt:
rút 596 bài của pool như Test.csv, mỗi cấu hình áp (beta, keep) của chính nó theo phân vị của 596 bài đó,
rồi mọi cấu hình được chấm trên cùng một nửa 298 bài như bảng Public. Với từng cặp cấu hình, in và ghi
`reports/tables/public_vs_cv.csv`: hiệu điểm kỳ vọng ± sd, hiệu Public thật, độ lệch tính bằng sd và tỷ lệ
lượt có hiệu nhỏ hơn hoặc bằng hiệu thật.

Chỉ để đối chiếu sau khi đã nộp: điểm Public không được dùng để chọn hay chỉnh cấu hình.

Chạy từ gốc repo (RUN_e5, RUN_t2 là PAPER_PRIORITY_REPORTS_DIR của hai lần chạy ANALYSIS tương ứng):
  uv run python scripts/public_vs_cv.py --run v4=reports:0.65318 --run e5=RUN_e5:0.66278 --run t2=RUN_t2:0.65290
"""

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from paper_priority.modules.evaluation import compute_competition_metric, cutoff_priority
from paper_priority.shared.config import DATA_DIR, SEED, TABLES_DIR

BATCH, HALF, N_DRAWS = 596, 298, 4000  # cỡ Test.csv, cỡ một nửa Public/Private, số lượt rút


@dataclass(frozen=True)
class Run:
    """OOF của pool và ngưỡng đã hiệu chỉnh của một cấu hình, kèm điểm Public của file nó sinh ra."""

    name: str
    oof: pd.DataFrame
    beta: float
    keep: float
    public: float


def load_run(spec: str) -> Run:
    name, rest = spec.split("=", 1)
    folder, public = rest.rsplit(":", 1)
    tables = Path(folder) / "tables"
    meta = json.loads((tables / "analysis_meta.json").read_text())
    return Run(
        name, pd.read_csv(tables / "oof_pool.csv"), meta["beta"], meta["keep"], float(public)
    )


def simulate(runs: list[Run], labels: np.ndarray, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Điểm của từng cấu hình trên cùng một nửa 298 bài, qua N_DRAWS lượt rút 596 bài của pool."""
    rng = np.random.default_rng(SEED)
    scores = {run.name: np.zeros(N_DRAWS) for run in runs}
    cols = {
        run.name: tuple(
            run.oof[c].to_numpy() for c in ("pred_gain", "pred_worth", "is_frontmatter")
        )
        for run in runs
    }
    for i in range(N_DRAWS):
        batch = rng.choice(len(labels), size=BATCH, replace=False)
        half = batch[:HALF]
        for run in runs:
            g, w, fm = cols[run.name]
            prio = cutoff_priority(g[batch], w[batch], fm[batch], run.beta, run.keep)
            scores[run.name][i] = compute_competition_metric(labels[half], prio[:HALF], ids[half])[
                0
            ]
    return scores


def compare(runs: list[Run], scores: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for a, b in combinations(reversed(runs), 2):
        diff = scores[a.name] - scores[b.name]
        observed = a.public - b.public
        rows.append(
            {
                "pair": f"{a.name} - {b.name}",
                "expected_mean": diff.mean(),
                "expected_sd": diff.std(),
                "public_diff": observed,
                "z": (observed - diff.mean()) / diff.std(),
                "share_le_public": float(np.mean(diff <= observed)),
            }
        )
    return pd.DataFrame(rows).round(4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run", action="append", required=True, help="<tên>=<thư mục báo cáo>:<Public>"
    )
    runs = [load_run(spec) for spec in ap.parse_args().run]
    ids = runs[0].oof["id"].to_numpy()
    if any(not np.array_equal(run.oof["id"].to_numpy(), ids) for run in runs):
        raise SystemExit("oof_pool.csv của các lần chạy không cùng thứ tự id")
    train = pd.read_csv(Path(DATA_DIR) / "train.csv").set_index("id")
    labels = train.loc[ids, "Label"].to_numpy(dtype=float)

    scores = simulate(runs, labels, ids)
    for run in runs:
        s = scores[run.name]
        print(
            f"{run.name}: beta={run.beta} keep={run.keep} | 298-split {s.mean():.4f} ± {s.std():.4f}"
        )
    table = compare(runs, scores)
    out = Path(TABLES_DIR) / "public_vs_cv.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
