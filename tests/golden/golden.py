"""Golden cho data-mining — chạy pipeline trong bản sao tạm, in sha256 các sản phẩm.

Dùng:  python3 -I tests/golden/golden.py <repo> [--python <trình thông dịch>]
       [--raw <thư mục CSV Kaggle>] [--config <configs/<tên>.env>]
- `--raw`: bản đóng băng 3 file Kaggle thay cho `<repo>/data/raw` (mặc định của `[golden] run`:
  ~/Kunne/Inputs/data-mining/golden-raw, khai ở `[golden] external` của .devvault.toml).
- Chạy trong thư mục tạm (không ghi vào repo); data + cache embedding được copy theo.
- Bỏ qua .env cục bộ và biến PAPER_PRIORITY_* của phiên gọi. Chỉ đọc cấu hình nộp đã chọn.
- Chỉ in thứ tất định: sha256 từng sản phẩm + vài số đo trích từ log (định dạng print/log đều khớp).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TABLES = ("validation_summary", "association_rules", "cluster_profiles", "error_analysis")
FIGURES = {
    "fig1": "fig1_label_venue_distribution",
    "fig2": "fig2_metric_sensitivity_curve",
    "fig3": "fig3_pillars_ablation",
    "fig4": "fig4_clusters_and_rules",
}
ARTIFACTS = {
    "submission": "artifacts/submission.csv",
    **{name: f"reports/tables/{name}.csv" for name in TABLES},
    **{name: f"reports/figures/{stem}.png" for name, stem in FIGURES.items()},
}
PATTERNS = {
    "nested_cv": r"Nested 5-Fold (?:Cutoff|Unbiased) CV Score \(id>=713\): ([0-9.]+ \(Q=[0-9.]+, R=[0-9.]+\))",
    "config": r"Calibrated Private-Target Config: (beta=[0-9.]+, keep_ratio=[0-9.]+)",
    "full_val": r"Full Val Score=([0-9.]+ \(Q=[0-9.]+, R=[0-9.]+\)) \| Private-298 Sim=([0-9.]+ ± [0-9.]+)",
    "recommended": r"Recommended \(priority > 0\): (\d+ / \d+)",
}
THREAD_KEYS = {"OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"}
CONFIG_KEYS = {
    *THREAD_KEYS,
    "PAPER_PRIORITY_SCIENCE_SCREEN",
    "PAPER_PRIORITY_EXTRA_BLOCKS",
    "PAPER_PRIORITY_FT_BLOCK",
    "PAPER_PRIORITY_PARTNER_BLEND",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_config(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    settings = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        key, sep, value = entry.partition("=")
        if not sep or key not in CONFIG_KEYS:
            raise ValueError(f"{path}:{line_no}: unsupported golden setting {key!r}")
        settings[key] = value
    return settings


def prepare_workdir(repo: Path, work: Path, raw_dir: Path | None) -> None:
    ignored = [
        ".git",
        ".venv",
        "__pycache__",
        "*.pyc",
        ".env",
        "reports",
        ".agents",
        ".pytest_cache",
        ".ruff_cache",
    ]
    if raw_dir is not None:
        ignored.append("data")
    shutil.copytree(repo, work, ignore=shutil.ignore_patterns(*ignored))
    if raw_dir is not None:
        shutil.copytree(raw_dir.expanduser().resolve(), work / "data" / "raw")
    for product in ARTIFACTS.values():  # bỏ sản phẩm cũ
        (work / product).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument(
        "--config", type=Path, help="named submission config (omit for the base model v4)"
    )
    ap.add_argument(
        "--save-submission", type=Path, help="copy the generated CSV out of the temporary directory"
    )
    args = ap.parse_args()
    try:
        settings = read_config(args.config)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    repo = args.repo.resolve()
    # pipeline chạy với cwd = thư mục tạm: đường dẫn trình thông dịch tương đối phải neo vào thư mục gọi lệnh
    # absolute(), KHÔNG resolve(): .venv/bin/python là symlink, đi theo nó sẽ ra Python gốc ngoài venv
    python = str(Path(args.python).absolute()) if os.sep in args.python else args.python
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "repo"
        prepare_workdir(repo, work, args.raw)
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.upper().startswith("PAPER_PRIORITY_") and key not in THREAD_KEYS
        }
        env.update(settings, PYTHONHASHSEED="0", MPLBACKEND="Agg", PYTHONPATH=str(work / "src"))
        cmd = [python, "-m", "paper_priority.app.main"]
        res = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            sys.stdout.write(f"PIPELINE FAILED rc={res.returncode}\n{res.stderr[-3000:]}\n")
            return 1
        log = res.stdout + "\n" + res.stderr
        if args.save_submission:
            shutil.copyfile(work / ARTIFACTS["submission"], args.save_submission)
        print("layout=new")
        for name, product in ARTIFACTS.items():
            p = work / product
            print(f"{name:20s} {sha(p) if p.exists() else 'MISSING'}")
        for name, pat in PATTERNS.items():
            m = re.search(pat, log)
            print(f"{name:20s} {' | '.join(m.groups()) if m else 'NOT FOUND'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
