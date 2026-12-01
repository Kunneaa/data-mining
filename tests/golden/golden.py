"""Golden cho data-mining — chạy pipeline trong bản sao tạm, in sha256 các sản phẩm.

Dùng:  python3 -I tests/golden/golden.py <repo> [--python <trình thông dịch>]
       [--raw <thư mục CSV Kaggle>] [--config <configs/<tên>.env>]
- `--raw`: bản đóng băng 3 file Kaggle thay cho `<repo>/data/raw` (mặc định của `[golden] run`:
  ~/Backups/data-mining/golden-raw, khai ở `[golden] external` của .devvault.toml).
- Tự nhận bố cục: cũ (pipeline.py ở gốc) hoặc mới (src/paper_priority).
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

# tên logic -> (đường dẫn bố cục cũ, đường dẫn bố cục mới)
ARTIFACTS = {
    "submission": ("Submission.csv", "artifacts/submission.csv"),
    "validation_summary": (
        "outputs/validation_summary.csv",
        "reports/tables/validation_summary.csv",
    ),
    "association_rules": ("outputs/association_rules.csv", "reports/tables/association_rules.csv"),
    "cluster_profiles": ("outputs/cluster_profiles.csv", "reports/tables/cluster_profiles.csv"),
    "error_analysis": ("outputs/error_analysis.csv", "reports/tables/error_analysis.csv"),
    "fig1": (
        "outputs/figures/fig1_label_venue_distribution.png",
        "reports/figures/fig1_label_venue_distribution.png",
    ),
    "fig2": (
        "outputs/figures/fig2_metric_sensitivity_curve.png",
        "reports/figures/fig2_metric_sensitivity_curve.png",
    ),
    "fig3": (
        "outputs/figures/fig3_pillars_ablation.png",
        "reports/figures/fig3_pillars_ablation.png",
    ),
    "fig4": (
        "outputs/figures/fig4_clusters_and_rules.png",
        "reports/figures/fig4_clusters_and_rules.png",
    ),
}
PATTERNS = {
    "nested_cv": r"Nested 5-Fold (?:Cutoff|Unbiased) CV Score \(id>=713\): ([0-9.]+ \(Q=[0-9.]+, R=[0-9.]+\))",
    "config": r"Calibrated Private-Target Config: (beta=[0-9.]+, keep_ratio=[0-9.]+)",
    "full_val": r"Full Val Score=([0-9.]+ \(Q=[0-9.]+, R=[0-9.]+\)) \| Private-298 Sim=([0-9.]+ ± [0-9.]+)",
    "recommended": r"Recommended \(priority > 0\): (\d+ / \d+)",
}
CONFIG_KEYS = {
    "PAPER_PRIORITY_EXTRA_BLOCKS",
    "PAPER_PRIORITY_FT_BLOCK",
    "PAPER_PRIORITY_KEEP",
    "PAPER_PRIORITY_TUNE_EXTRA_BLOCKS",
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
    ignored = [".git", ".venv", "__pycache__", "*.pyc", ".env"]
    if raw_dir is not None:
        ignored.append("data")
    shutil.copytree(repo, work, ignore=shutil.ignore_patterns(*ignored))
    if raw_dir is not None:
        shutil.copytree(raw_dir.expanduser().resolve(), work / "data" / "raw")
    # Bỏ sản phẩm cũ; bố cục cũ dùng Submission.csv ở gốc làm template nên đặt lại bằng file mẫu.
    sample = work / "data" / "raw" / "Submission.csv"
    if (work / "Submission.csv").exists() and sample.exists():
        shutil.copyfile(sample, work / "Submission.csv")
    for old, new in ARTIFACTS.values():
        for rel in (old, new):
            if rel != "Submission.csv":
                (work / rel).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--raw", type=Path, default=None)
    ap.add_argument("--config", type=Path, help="named submission config (defaults to v4 settings)")
    args = ap.parse_args()
    try:
        settings = read_config(args.config)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    repo = args.repo.resolve()
    # pipeline chạy với cwd = thư mục tạm: đường dẫn trình thông dịch tương đối phải neo vào thư mục gọi lệnh
    # absolute(), KHÔNG resolve(): .venv/bin/python là symlink, đi theo nó sẽ ra Python gốc ngoài venv
    python = str(Path(args.python).absolute()) if os.sep in args.python else args.python
    new_layout = (repo / "src" / "paper_priority" / "app" / "main.py").exists()
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "repo"
        prepare_workdir(repo, work, args.raw)
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.upper().startswith("PAPER_PRIORITY_")
        }
        env.update(settings, PYTHONHASHSEED="0", MPLBACKEND="Agg")
        if new_layout:
            env["PYTHONPATH"] = str(work / "src")
            cmd = [python, "-m", "paper_priority.app.main"]
        else:
            cmd = [python, "pipeline.py"]
        res = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            sys.stdout.write(f"PIPELINE FAILED rc={res.returncode}\n{res.stderr[-3000:]}\n")
            return 1
        log = res.stdout + "\n" + res.stderr
        print(f"layout={'new' if new_layout else 'old'}")
        for name, (old, new) in ARTIFACTS.items():
            p = work / new if (work / new).exists() else work / old
            print(f"{name:20s} {sha(p) if p.exists() else 'MISSING'}")
        for name, pat in PATTERNS.items():
            m = re.search(pat, log)
            print(f"{name:20s} {' | '.join(m.groups()) if m else 'NOT FOUND'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
